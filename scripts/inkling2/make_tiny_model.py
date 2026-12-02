"""Build a randomly initialised tiny Inkling-2-Mini (model_type `inkling2_loop`) for export testing.

    python make_tiny_model.py --output tiny-inkling2-mini
    python make_tiny_model.py --output tiny-inkling2-mini-nvfp4 --quantized --logit-scale 40

Keeps the real tokenizer / processor / chat template and the same architecture features as
thinkingmachines/Inkling-2-Mini, shrunk so it runs in seconds on CPU:

  - 6 decoder layers, attn-res block size 2, loop over layers [2, 4) x 3 passes
  - layer types alternate sliding / full so every decoder layer class is exercised:
        0 sliding  1 full | 2 sliding(loop)  3 full(loop) | 4 sliding  5 full
  - MoE: 8 experts, top-2
  - tiny vision tower (2 layers)
"""

import argparse
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from transformers import AutoProcessor, AutoTokenizer, Inkling2LoopConfig, Inkling2LoopForConditionalGeneration

REPO = "thinkingmachines/Inkling-2-Mini"
TOKENIZER_FILES = [
    "chat_template.jinja",
    "generation_config.json",
    "processor_config.json",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "tiktoken/tokenizer.model",
]

HIDDEN = 64


def build_config() -> Inkling2LoopConfig:
    num_layers = 6
    text_config = dict(
        model_type="inkling2_loop_text",
        vocab_size=201024,
        unpadded_vocab_size=200058,
        hidden_size=HIDDEN,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        swa_num_attention_heads=4,
        swa_num_key_value_heads=2,
        swa_head_dim=16,
        sliding_window_size=16,
        d_rel=4,
        rel_extent=32,
        log_scaling_n_floor=8,  # small so log scaling is actually active at short sequence lengths
        log_scaling_alpha=0.1,
        layer_types=["hybrid_sliding" if i % 2 == 0 else "hybrid" for i in range(num_layers)],
        n_layers_per_attn_res_block=2,
        n_routed_experts=8,
        num_experts_per_tok=2,
        intermediate_size=32,
        sconv_kernel_size=4,
        route_scale=8.0,
        final_logit_softcapping=30.0,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        loop_config={"core_start": 2, "core_end": 4, "num_passes": 3, "gate_rank": 8},
        eos_token_id=200006,
    )
    vision_config = dict(
        model_type="inkling2_vision",
        text_hidden_size=HIDDEN,
        temporal_patch_size=2,
        native_patch_size=20,
        adapter_merge_size=2,
        projection_hidden_dim=64,
        projector_bias=False,
        hidden_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        mlp_ratio=2.0,
        posemb_grid_size=8,
        layer_norm_eps=1e-5,
    )
    return Inkling2LoopConfig(text_config=text_config, vision_config=vision_config, eos_token_id=200006)


def randomize_zero_init(model: torch.nn.Module, std: float = 0.02) -> None:
    """HF init zeros several learned queries / static conv taps. Give them random values so the
    exported graph is checked against non-trivial numerics (zero queries => uniform attention)."""
    g = torch.Generator().manual_seed(0)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith(".query") or name.endswith("static_weight"):
                p.copy_(torch.randn(p.shape, generator=g) * std * 10)
            elif name.endswith("e_score_correction_bias"):
                p.copy_(torch.randn(p.shape, generator=g) * 0.01)
            elif name.endswith(".scale"):
                p.copy_(1.0 + torch.randn(p.shape, generator=g) * 0.1)


# ----------------------------------------------------------------------------------------------------------------
# Released checkpoint format (thinkingmachines/Inkling-2-Mini): ModelOpt NVFP4 / MXFP8 experts
# ----------------------------------------------------------------------------------------------------------------
# Experts of the first layers are NVFP4: two E2M1 codes per byte (even column in the low nibble), one E4M3 scale per
# 16 columns, and a per-expert factor `amax / outer_scale_denominator` (denominator 6 * 448). The last layers are MXFP8:
# E4M3 values with one UE8M0 power-of-two scale per 32 columns. Everything else is bf16, the queries of the block
# attention residuals and the router bias are fp32. As in the release, layers [0, n - 2) are NVFP4, the rest MXFP8.

E2M1_VALUES = torch.tensor([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0])
NVFP4_DENOMINATOR = 6.0 * 448.0


def _e2m1_encode(x: torch.Tensor) -> torch.Tensor:
    """Nearest E2M1 code (4 bits, sign in bit 3) of every value of `x` (already divided by its scale)."""
    magnitude = x.abs().clamp(max=6.0)
    code = (magnitude[..., None] - E2M1_VALUES).abs().argmin(-1)
    return (code | ((x < 0).long() << 3)).to(torch.uint8)


def _e2m1_decode(code: torch.Tensor) -> torch.Tensor:
    values = E2M1_VALUES[(code & 7).long()]
    return torch.where((code & 8).bool(), -values, values)


def quantize_nvfp4(w: torch.Tensor):
    """(experts, rows, cols) float -> packed uint8 codes, E4M3 block scales, amax, denominator.

    Block scales follow the "four over six" rule of the release: every 16-value block is scaled so its maximum maps to
    6 or to 4, whichever gives the lower mean absolute error after rounding.
    """
    experts, rows, cols = w.shape
    amax = w.abs().amax(dim=(1, 2)).float()
    factor = (amax / NVFP4_DENOMINATOR).clamp(min=1e-12)[:, None, None, None]
    blocks = w.float().reshape(experts, rows, cols // 16, 16)
    block_max = blocks.abs().amax(-1, keepdim=True)
    best_codes, best_scale, best_err = None, None, None
    for target in (6.0, 4.0):
        scale = (block_max / (target * factor)).clamp(max=448.0).to(torch.float8_e4m3fn)
        real_scale = scale.float() * factor
        codes = _e2m1_encode(blocks / real_scale.clamp(min=1e-30))
        err = (_e2m1_decode(codes) * real_scale - blocks).abs().mean(-1, keepdim=True)
        if best_err is None:
            best_codes, best_scale, best_err = codes, scale, err
        else:
            better = err < best_err
            best_codes = torch.where(better, codes, best_codes)
            best_scale = torch.where(better, scale.float(), best_scale.float()).to(torch.float8_e4m3fn)
            best_err = torch.minimum(err, best_err)
    codes = best_codes.reshape(experts, rows, cols)
    packed = (codes[..., 0::2] | (codes[..., 1::2] << 4)).to(torch.uint8)
    return packed, best_scale.reshape(experts, rows, cols // 16), amax, torch.tensor([NVFP4_DENOMINATOR])


def quantize_mxfp8(w: torch.Tensor):
    """(experts, rows, cols) float -> E4M3 values and UE8M0 scales (one per 32 columns)."""
    experts, rows, cols = w.shape
    blocks = w.float().reshape(experts, rows, cols // 32, 32)
    block_max = blocks.abs().amax(-1, keepdim=True).clamp(min=1e-30)
    exponent = torch.ceil(torch.log2(block_max / 448.0)).clamp(-127, 127)
    values = (blocks / torch.exp2(exponent)).to(torch.float8_e4m3fn)
    return values.reshape(experts, rows, cols), (exponent[..., 0] + 127).to(torch.uint8)


def dequantize_reference(tensors: dict, prefix: str) -> torch.Tensor:
    """Independent reference decoder of one expert tensor, to check what transformers loads."""
    weight, scale = tensors[prefix], tensors[prefix + "_scale"]
    if prefix + "_amax" in tensors:
        codes = torch.stack([weight & 15, weight >> 4], dim=-1).flatten(-2)
        values = _e2m1_decode(codes).reshape(*scale.shape, 16) * scale.float()[..., None]
        factor = tensors[prefix + "_amax"] / tensors[prefix + "_outer_scale_denominator"]
        return (values * factor[:, None, None, None]).flatten(-2)
    values = weight.float().reshape(*scale.shape, 32) * torch.exp2(scale.float() - 127)[..., None]
    return values.flatten(-2)


def convert_to_released_format(output: Path):
    """Rewrites the saved float checkpoint in `output` in the ModelOpt NVFP4 / MXFP8 layout of the release."""
    import json
    import re

    from safetensors.torch import load_file, save_file

    config = json.loads((output / "config.json").read_text())
    num_layers = config["text_config"]["num_hidden_layers"]
    mxfp8_layers = set(range(num_layers - 2, num_layers))
    tensors = load_file(output / "model.safetensors")
    out, groups = {}, {"fp32": [], "bf16": [], "nvfp4": [], "mxfp8": [], "unembed": []}
    for name, t in tensors.items():
        m = re.match(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.(w13|w2)_weight$", name)
        if m:
            if int(m.group(1)) in mxfp8_layers:
                out[name], out[name + "_scale"] = quantize_mxfp8(t)
                groups["mxfp8"].append(name)
            else:
                packed, scale, amax, den = quantize_nvfp4(t)
                out[name], out[name + "_scale"] = packed, scale
                out[name + "_amax"], out[name + "_outer_scale_denominator"] = amax, den
                groups["nvfp4"].append(name)
        elif re.search(r"attn_res\.|middle_cycle_cross_pass|mlp\.gate\.bias", name):
            out[name] = t.float()
            groups["fp32"].append(name)
        else:
            out[name] = t.to(torch.bfloat16)
            groups["unembed" if name == "model.llm.unembed.weight" else "bf16"].append(name)
    save_file(out, output / "model.safetensors", metadata={"format": "pt"})
    index = output / "model.safetensors.index.json"
    if index.exists():
        index.unlink()

    # config.json and hf_quant_config.json as in the release
    config["dtype"] = "bfloat16"
    config["quantization_config"] = {"quant_method": "modelopt", "quant_algo": "NVFP4"}
    (output / "config.json").write_text(json.dumps(config, indent=2))
    cast = {"weight_block_shape": [], "weight_transform": "cast", "required_activation_quantization": None}
    parameter_groups = [
        {"compute_dtype": "float32", "output_dtype": "float32", **cast, "tensors": sorted(groups["fp32"])},
        {"compute_dtype": "bfloat16", "output_dtype": "bfloat16", **cast, "tensors": sorted(groups["bf16"])},
        {
            "compute_dtype": "nvfp4",
            "output_dtype": "uint8",
            "required_activation_quantization": {
                "amax_type": "per_token",
                "block_size": 16,
                "format": "nvfp4_e2m1",
                "rounding": "nearest",
                "scale_dtype": "float8_e4m3fn",
                "scale_selection_rule": "fouroversix_mae",
            },
            "weight_block_shape": [1, 16],
            "weight_scale_format": "amax_denominator",
            "weight_transform": "nvfp4_nearest",
            "tensors": sorted(groups["nvfp4"]),
        },
        {
            "compute_dtype": "mxfp8",
            "output_dtype": "float8_e4m3fn",
            "required_activation_quantization": {
                "block_size": 32,
                "format": "mxfp8_e4m3",
                "rounding": "nearest",
                "scale_dtype": "ue8m0",
            },
            "weight_block_shape": [32, 32],
            "weight_transform": "mxfp8_nearest",
            "tensors": sorted(groups["mxfp8"]),
        },
        {
            "compute_dtype": "bfloat16",
            "fwd_output_dtype": "float32",
            "output_dtype": "bfloat16",
            **cast,
            "tensors": groups["unembed"],
        },
    ]
    quant_config = {"model": {"parameter_groups": parameter_groups}, "quant_method": "modelopt"}
    (output / "hf_quant_config.json").write_text(json.dumps(quant_config, indent=2))

    # what transformers should load for the experts
    reference = {name: dequantize_reference(out, name) for name in groups["nvfp4"] + groups["mxfp8"]}
    torch.save(reference, output / "expert_reference.pt")
    print(f"released format: {len(groups['nvfp4'])} NVFP4 + {len(groups['mxfp8'])} MXFP8 expert tensors")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    ap.add_argument(
        "--quantized",
        action="store_true",
        help="write the checkpoint in the released ModelOpt NVFP4 / MXFP8 format (bf16 + quantized experts)",
    )
    ap.add_argument(
        "--logit-scale",
        type=float,
        default=1.0,
        help="scale the lm head: random weights give near-uniform logits, a scale of ~40 makes greedy decoding "
        "meaningful when comparing lossy (int4) exports",
    )
    args = ap.parse_args()

    torch.manual_seed(0)
    config = build_config()
    model = Inkling2LoopForConditionalGeneration(config).to(getattr(torch, args.dtype)).eval()
    randomize_zero_init(model)
    if args.logit_scale != 1.0:
        with torch.no_grad():
            model.lm_head.weight.mul_(args.logit_scale)

    n_params = sum(p.numel() for p in model.parameters())
    print(f"params: {n_params / 1e6:.2f}M")

    args.output.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(args.output)

    src = Path(snapshot_download(REPO, allow_patterns=TOKENIZER_FILES))
    AutoTokenizer.from_pretrained(src).save_pretrained(args.output)
    try:
        AutoProcessor.from_pretrained(src).save_pretrained(args.output)
    except Exception as e:  # processor is optional for text-only export
        print(f"processor not saved: {e}")
    # keep the original generation config (eos etc.)
    (args.output / "generation_config.json").write_bytes((src / "generation_config.json").read_bytes())
    if args.quantized:
        convert_to_released_format(args.output)
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
