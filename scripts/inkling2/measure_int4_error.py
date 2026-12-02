"""How much does re-quantizing the released NVFP4 / MXFP8 experts to OpenVINO int4 lose?

Fetches a few experts of some layers of thinkingmachines/Inkling-2-Mini with HTTP range requests (no full download),
dequantizes them exactly as transformers does, then quantizes them to int4 the way NNCF's data-free weight compression
does (round to nearest, per output channel groups along the input dimension) for several group sizes and modes.
The error is relative to the dequantized checkpoint weights, which are the best the export can reproduce.

    python measure_int4_error.py --layers 0 10 20 --experts 4
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
from make_tiny_model import dequantize_reference  # noqa: E402
from remote_safetensors import RemoteSafetensors  # noqa: E402

REPO = "thinkingmachines/Inkling-2-Mini"
FILE = "model-00001-of-00001.safetensors"


def int4_rtn(w: torch.Tensor, group_size: int, symmetric: bool) -> torch.Tensor:
    """Fake-quantized `w` (rows, cols): int4 round to nearest, one scale (and zero point) per `group_size` columns."""
    rows, cols = w.shape
    g = w.reshape(rows, cols // group_size, group_size)
    if symmetric:
        # NNCF INT4_SYM: levels -8..7, scale from the signed value of largest magnitude
        max_abs = g.abs().amax(-1, keepdim=True)
        scale = (max_abs / 8).clamp(min=1e-12)
        q = torch.round(g / scale).clamp(-8, 7)
        return (q * scale).reshape(rows, cols)
    # NNCF INT4_ASYM: levels 0..15 with a zero point
    lo, hi = g.amin(-1, keepdim=True), g.amax(-1, keepdim=True)
    scale = ((hi - lo) / 15).clamp(min=1e-12)
    zero = torch.round(-lo / scale).clamp(0, 15)
    q = torch.round(g / scale + zero).clamp(0, 15)
    return ((q - zero) * scale).reshape(rows, cols)


def int8_channel(w: torch.Tensor) -> torch.Tensor:
    """NNCF INT8_ASYM per output channel, for scale."""
    lo, hi = w.amin(-1, keepdim=True), w.amax(-1, keepdim=True)
    scale = ((hi - lo) / 255).clamp(min=1e-12)
    zero = torch.round(-lo / scale).clamp(0, 255)
    return (torch.round(w / scale + zero).clamp(0, 255) - zero) * scale


def rel_error(ref: torch.Tensor, approx: torch.Tensor) -> float:
    return ((approx - ref).norm() / ref.norm()).item()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 10, 20])
    ap.add_argument("--experts", type=int, default=4, help="first N experts of every layer")
    ap.add_argument("--group-sizes", type=int, nargs="+", default=[16, 32, 64, 128])
    args = ap.parse_args()

    f = RemoteSafetensors(REPO, FILE)
    configs = [(gs, sym) for gs in args.group_sizes for sym in (False, True)]
    header = "layer  tensor  format  " + "  ".join(f"{'s' if s else 'a'}{g:<5d}" for g, s in configs) + "  int8"
    print("relative Frobenius error vs the dequantized checkpoint weights  (aN = int4 asym group N, sN = int4 sym)")
    print(header)
    for layer in args.layers:
        for which in ("w13", "w2"):
            prefix = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
            tensors = {prefix: f.get(prefix, rows=args.experts), prefix + "_scale": f.get(prefix + "_scale", rows=args.experts)}
            fmt = "MXFP8"
            if prefix + "_amax" in f.keys():
                fmt = "NVFP4"
                tensors[prefix + "_amax"] = f.get(prefix + "_amax")[: args.experts]
                tensors[prefix + "_outer_scale_denominator"] = f.get(prefix + "_outer_scale_denominator")
            w = dequantize_reference(tensors, prefix).float()  # (experts, out, in)
            errors = {c: 0.0 for c in configs}
            err8 = 0.0
            for e in range(w.shape[0]):
                for c in configs:
                    errors[c] += rel_error(w[e], int4_rtn(w[e], *c)) / w.shape[0]
                err8 += rel_error(w[e], int8_channel(w[e])) / w.shape[0]
            cells = "  ".join(f"{errors[c]:.4f}" for c in configs)
            print(f"{layer:5d}  {which:6s}  {fmt:6s}  {cells}  {err8:.4f}")


if __name__ == "__main__":
    main()
