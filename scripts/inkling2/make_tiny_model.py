"""Build a randomly initialised tiny Inkling-2-Mini (model_type `inkling2_loop`) for export testing.

    python make_tiny_model.py --output tiny-inkling2-mini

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    args = ap.parse_args()

    torch.manual_seed(0)
    config = build_config()
    model = Inkling2LoopForConditionalGeneration(config).to(getattr(torch, args.dtype)).eval()
    randomize_zero_init(model)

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
    print(f"saved to {args.output}")


if __name__ == "__main__":
    main()
