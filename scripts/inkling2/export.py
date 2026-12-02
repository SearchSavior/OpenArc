"""Export Inkling 2 (`inkling2_loop`) to OpenVINO IR through optimum-intel.

    python export.py --model thinkingmachines/Inkling-2-Mini --output Inkling-2-Mini-ov
    python export.py --model tiny-inkling2-mini --output tiny-inkling2-mini-ov --weight-format fp32
    python export.py --model tiny-inkling2-mini --output tiny-inkling2-mini-int4-ov --weight-format int4 --group-size 16
    python export.py --model thinkingmachines/Inkling-2-Mini --output Inkling-2-Mini-nvfp4-ov --weight-format nvfp4

Any other `main_export` option can be added here as needed; the model support itself lives in `optimum_inkling2`.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import optimum_inkling2  # noqa: E402,F401  registers inkling2_loop in optimum-intel

from optimum.exporters.openvino import main_export  # noqa: E402
from optimum.exporters.openvino.__main__ import _main_quantize  # noqa: E402
from optimum.intel import OVConfig, OVWeightQuantizationConfig  # noqa: E402

# Kept in their original precision when compressing weights: the modules transformers keeps in fp32 for Inkling 2
# (`_keep_in_fp32_modules_strict`) that are matmuls in the IR: the MoE router and the loop message gates. The
# message gates have rank `loop_gate_rank` (64), too narrow for int4 groups anyway. Also the short convolutions
# (GroupConvolution in the IR, fp32 in transformers as well).
IGNORED_SCOPE = {
    "patterns": [
        r".*\.mlp\.gate/.*MatMul.*",
        r".*message_gate\.(forget|message)_gate_proj/.*MatMul.*",
    ],
    "types": ["GroupConvolution"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="HF repo id or local path")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument(
        "--weight-format",
        default="fp32",
        choices=["fp32", "fp16", "int8", "int4", "nvfp4"],
        help="fp32 / fp16 keep the weights, int8 / int4 compress them with NNCF. nvfp4 (NVFP4 / MXFP8 checkpoints "
        "only) keeps every expert in its checkpoint format, NVFP4 or MXFP8 (see nncf_inkling2.py)",
    )
    ap.add_argument(
        "--other-weights",
        default="int8",
        choices=["int8", "none"],
        help="with --weight-format nvfp4: compression of the weights other than the experts",
    )
    ap.add_argument(
        "--group-size",
        type=int,
        default=None,
        help="int4 group size (NNCF default 128); the tiny test model needs a small one, e.g. 16",
    )
    args = ap.parse_args()

    # The released checkpoints (thinkingmachines/Inkling-2-Mini) store the MoE experts in NVFP4 (layers 0-19) and
    # MXFP8 (layers 20-23). transformers dequantizes them while loading (`Inkling2LoopDequantizeExperts` in its
    # conversion mapping; the "Unknown quantization type modelopt" warning only means no quantized kernels are used),
    # so the export sees a regular bf16 model, and int8 / int4 re-compress its weights with NNCF.
    quantization_config = None
    if args.weight_format in ("int8", "int4"):
        bits = int(args.weight_format[3:])
        group_kwargs = {"group_size": args.group_size} if args.group_size is not None and bits == 4 else {}
        quantization_config = OVWeightQuantizationConfig(
            bits=bits,
            ignored_scope=IGNORED_SCOPE,
            # weights whose input size is not a multiple of the group size (the relative position bias matmuls with
            # d_rel = 16 inputs, the vision patch embedding with 3 * 20 * 20 inputs) get a smaller group size
            group_size_fallback="adjust" if bits == 4 else None,
            **group_kwargs,
        )
        ov_config = OVConfig(quantization_config=quantization_config)
    elif args.weight_format == "nvfp4":
        from nncf_inkling2 import expert_formats

        if not expert_formats(args.model):  # fail before the export when the checkpoint has no NVFP4 / MXFP8 experts
            sys.exit(f"{args.model}: no NVFP4 / MXFP8 experts in hf_quant_config.json")
        # export with fp16 weights (no automatic int8 compression), the experts are re-encoded afterwards
        ov_config = OVConfig(dtype="fp16")
    else:
        ov_config = OVConfig(dtype=args.weight_format)

    task = "image-text-to-text"
    main_export(
        model_name_or_path=args.model,
        output=args.output,
        task=task,
        ov_config=ov_config,
        library_name="transformers",
        convert_tokenizer=True,
    )
    if quantization_config is not None:
        # as `optimum-cli export openvino`: weight compression is a second step on the exported IR
        _main_quantize(
            model_name_or_path=args.model,
            task=task,
            library_name="transformers",
            quantization_config=quantization_config,
            output=args.output,
            cache_dir=None,
        )
    if args.weight_format == "nvfp4":
        from nncf_inkling2 import compress_like_checkpoint

        compress_like_checkpoint(args.output, args.model, other=args.other_weights)
    print(f"exported to {args.output}")


if __name__ == "__main__":
    main()
