"""Checks the traceable language model forward used for export against transformers, in PyTorch.

Prefill + cached decode steps with the flat `cache_params` of the export, compared with the full (no cache)
transformers forward on the same tokens.

    python check_torch_forward.py --model tiny-inkling2-mini
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent))
import optimum_inkling2 as oi  # noqa: E402
from transformers import AutoModelForImageTextToText  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--prompt-len", type=int, default=21)
    ap.add_argument("--decode-steps", type=int, default=6)
    ap.add_argument("--atol", type=float, default=1e-4)
    args = ap.parse_args()

    torch.manual_seed(0)
    model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float32).eval()
    text_model = model.model.language_model
    vocab = model.config.text_config.unpadded_vocab_size
    total = args.prompt_len + args.decode_steps
    input_ids = torch.randint(0, vocab, (1, total))

    with torch.no_grad():
        ref = model(input_ids=input_ids, use_cache=False).logits

        conv_shapes, kv_shapes = oi.cache_slot_shapes(model.config, 1, 0)
        cache = [torch.zeros(s) for slot in conv_shapes for s in slot]
        for s in kv_shapes:
            cache += [torch.zeros(s), torch.zeros(s)]

        worst = 0.0
        pos = 0
        chunks = [args.prompt_len] + [1] * args.decode_steps
        for n in chunks:
            ids = input_ids[:, pos : pos + n]
            embeds = text_model.embed_tokens(ids)
            mask = torch.ones(1, pos + n, dtype=torch.int64)
            position_ids = torch.arange(pos, pos + n)[None]
            logits, cache = oi.inkling2_loop_language_model_forward(
                text_model, model.lm_head, model.logit_softcap, embeds, mask, position_ids, cache
            )
            diff = (logits - ref[:, pos : pos + n]).abs().max().item()
            worst = max(worst, diff)
            print(f"tokens [{pos:3d}, {pos + n:3d})  max |diff| = {diff:.3e}")
            pos += n
    scale = ref.abs().max().item()
    print(f"worst {worst:.3e} (logit scale {scale:.3e})")
    if worst > args.atol:
        sys.exit("FAILED")
    print("OK")


if __name__ == "__main__":
    main()
