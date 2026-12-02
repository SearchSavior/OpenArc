"""Checks the NNCF patch on real Inkling-2-Mini experts (fetched with HTTP range requests).

For a few experts of an NVFP4 layer and of an MXFP8 layer: dequantize as transformers does (bf16, like the export),
put the weight in a small OpenVINO model with a batched MatMul (the layout of the exported MoE), compress it with NNCF
(stock and patched NVFP4; MXFP8_E4M3; int4 for comparison), run it on the CPU plugin and compare the weights it
computes with with the checkpoint's.

    python check_nncf_experts.py --experts 4
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
import nncf_inkling2  # noqa: E402
from make_tiny_model import dequantize_reference  # noqa: E402
from remote_safetensors import RemoteSafetensors  # noqa: E402


def fetch(f, layer, which, experts):
    prefix = f"model.llm.layers.{layer}.mlp.experts.{which}_weight"
    t = {prefix: f.get(prefix, rows=experts), prefix + "_scale": f.get(prefix + "_scale", rows=experts)}
    if prefix + "_amax" in f.keys():
        t[prefix + "_amax"] = f.get(prefix + "_amax")[:experts]
        t[prefix + "_outer_scale_denominator"] = f.get(prefix + "_outer_scale_denominator")
    return dequantize_reference(t, prefix).float()


def run(weight: np.ndarray, mode, **kwargs) -> np.ndarray:
    """Weights the CPU plugin uses after NNCF compression of a batched MatMul with constant (E, out, in)."""
    import nncf
    import openvino as ov
    from openvino import opset13 as ops

    experts, _, cols = weight.shape
    x = ops.parameter([experts, -1, cols], ov.Type.f32, name="x")
    # weights stored as f16, as in the exported IR
    w = ops.convert(ops.constant(weight.astype(np.float16)), ov.Type.f32)
    model = ov.Model([ops.matmul(x, w, False, True)], [x])
    if mode is not None:
        model = nncf.compress_weights(model, mode=mode, ratio=1.0, all_layers=True, **kwargs)
    compiled = ov.Core().compile_model(model, "CPU", {"INFERENCE_PRECISION_HINT": "f32"})
    eye = np.broadcast_to(np.eye(cols, dtype=np.float32), (experts, cols, cols)).copy()
    return compiled(eye)[0].transpose(0, 2, 1)


def main():
    import nncf

    ap = argparse.ArgumentParser()
    ap.add_argument("--experts", type=int, default=4)
    args = ap.parse_args()
    f = RemoteSafetensors("thinkingmachines/Inkling-2-Mini", "model-00001-of-00001.safetensors")
    M = nncf.CompressWeightsMode
    for layer, which in ((0, "w2"), (19, "w13"), (20, "w2"), (23, "w13")):
        ref = fetch(f, layer, which, args.experts)
        ref16 = ref.to(torch.bfloat16).float().numpy()  # what the export traces
        ref = ref.numpy()
        fmt = "NVFP4" if layer < 20 else "MXFP8"
        print(f"layer {layer} {which} ({fmt} in the checkpoint), experts 0..{args.experts - 1}, shape {ref.shape}")
        configs = [("fp16 (no compression)", None, {})]
        if fmt == "NVFP4":
            configs += [("NVFP4 stock NNCF", M.NVFP4, {"group_size": 16}), ("NVFP4 patched", "patched", {})]
        else:
            configs += [("MXFP8_E4M3", M.MXFP8_E4M3, {"group_size": 32})]
        configs += [("INT4_ASYM g128", M.INT4_ASYM, {"group_size": 128})]
        for name, mode, kw in configs:
            if mode == "patched":
                nncf_inkling2.patch_nncf_nvfp4()
                mode, kw = M.NVFP4, {"group_size": 16}
            got = run(ref16, mode, **kw)
            rel = np.linalg.norm(got - ref) / np.linalg.norm(ref)
            # relative to each value; values that are 0 in the checkpoint must stay 0
            nz = ref != 0
            per_value = np.abs(got[nz] - ref[nz]) / np.abs(ref[nz])
            zeros_kept = np.mean(got[~nz] == 0) if (~nz).any() else 1.0
            print(
                f"   {name:24s} rel err {rel:.2e}   per-value max {per_value.max():.2e} "
                f"p99.9 {np.quantile(per_value, 0.999):.2e}   zeros kept {zeros_kept:.1%}"
            )


if __name__ == "__main__":
    main()
