"""End-to-end check of an exported Inkling 2 model against transformers.

Loads the IR with `OVModelForVisualCausalLM` (optimum-intel runtime, registered by `optimum_inkling2`) and compares
with the PyTorch model:
  1. vision features of an image
  2. prefill logits and logits of cached decode steps (stateful language model), for a text and an image prompt
  3. greedy generation

    python check_ov_parity.py --model tiny-inkling2-mini --ov-model tiny-inkling2-mini-ov
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
import optimum_inkling2 as oi  # noqa: E402
from optimum.intel import OVModelForVisualCausalLM  # noqa: E402
from transformers import AutoModelForImageTextToText, AutoProcessor  # noqa: E402

FAILURES = []
# --lossy: compressed (int8 / int4) exports are compared by cosine similarity and top-1 agreement of the logits
LOSSY = {"enabled": False, "min_cos": 0.99}


def report(name, a, b, atol):
    a, b = torch.as_tensor(a).float(), torch.as_tensor(b).float()
    diff = (a - b).abs().max().item()
    if not LOSSY["enabled"]:
        ok = diff <= atol
        print(f"{'ok  ' if ok else 'FAIL'} {name:<40} max |diff| = {diff:.3e}")
    else:
        a2, b2 = a.reshape(-1, a.shape[-1]), b.reshape(-1, b.shape[-1])
        cos = torch.nn.functional.cosine_similarity(a2, b2, dim=-1).min().item()
        top1 = (a2.argmax(-1) == b2.argmax(-1)).float().mean().item()
        rel = diff / b.abs().max().item()
        ok = cos >= LOSSY["min_cos"]
        print(f"{'ok  ' if ok else 'FAIL'} {name:<40} min cos {cos:.5f}  top-1 agree {top1:6.1%}  max rel diff {rel:.3e}")
    if not ok:
        FAILURES.append(name)


def test_image(seed=0, size=(130, 90)):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size[1], size[0], 3), dtype=np.uint8))


def build_inputs(processor, text, image=None):
    content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": text}]
    prompt = processor.apply_chat_template(
        [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
    )
    return processor(text=[prompt], images=image, return_tensors="pt")


def check_prompt(name, pt_model, ov_model, inputs, decode_steps, atol):
    input_ids = inputs["input_ids"]
    vocab = pt_model.config.text_config.unpadded_vocab_size
    extra = torch.randint(0, vocab, (1, decode_steps), generator=torch.Generator().manual_seed(1))
    full_ids = torch.cat([input_ids, extra], dim=1)
    pt_kwargs = {k: v for k, v in inputs.items() if k not in ("input_ids", "attention_mask")}

    with torch.no_grad():
        ref = pt_model(input_ids=full_ids, use_cache=False, **pt_kwargs).logits

    # prefill + decode through the OpenVINO runtime, one token at a time after the prompt
    out = ov_model(**inputs)
    report(f"{name}: prefill logits", out.logits, ref[:, : input_ids.shape[1]], atol)
    past = out.past_key_values
    for step in range(decode_steps):
        length = input_ids.shape[1] + step + 1
        # like generate: only the new token, the past is in the model state
        out = ov_model(
            input_ids=full_ids[:, length - 1 : length],
            attention_mask=torch.ones(1, length, dtype=torch.int64),
            past_key_values=past,
        )
        past = out.past_key_values
        report(f"{name}: decode step {step}", out.logits[:, -1], ref[:, length - 1], atol)

    # greedy generation
    with torch.no_grad():
        pt_gen = pt_model.generate(**inputs, max_new_tokens=8, do_sample=False)
    ov_gen = ov_model.generate(**inputs, max_new_tokens=8, do_sample=False)
    same = torch.equal(pt_gen, ov_gen)
    if LOSSY["enabled"]:
        new_pt, new_ov = pt_gen[0, input_ids.shape[1] :], ov_gen[0, input_ids.shape[1] :]
        prefix = int((new_pt == new_ov).long().cumprod(0).sum())
        print(f"info {name + ': greedy generate':<40} first {prefix}/{len(new_pt)} tokens identical")
        return
    print(f"{'ok  ' if same else 'FAIL'} {name + ': greedy generate':<40} {ov_gen[0, input_ids.shape[1]:].tolist()}")
    if not same:
        print(f"     transformers: {pt_gen[0, input_ids.shape[1]:].tolist()}")
        FAILURES.append(f"{name}: generate")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="the PyTorch model that was exported")
    ap.add_argument("--ov-model", required=True)
    ap.add_argument("--decode-steps", type=int, default=4)
    ap.add_argument("--atol", type=float, default=1e-4)
    ap.add_argument("--inference-precision", default="f32", help="CPU INFERENCE_PRECISION_HINT")
    ap.add_argument(
        "--lossy",
        type=float,
        nargs="?",
        const=0.99,
        default=None,
        metavar="MIN_COS",
        help="compressed export: pass if the logits cosine similarity is >= MIN_COS (default 0.99); greedy "
        "generation is reported, not checked",
    )
    args = ap.parse_args()
    if args.lossy is not None:
        LOSSY.update(enabled=True, min_cos=args.lossy)

    pt_model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.float32).eval()
    processor = AutoProcessor.from_pretrained(args.model)
    # f32 inference: CPUs with bf16 support default to bf16 inference precision
    ov_config = {"INFERENCE_PRECISION_HINT": args.inference_precision}
    ov_model = OVModelForVisualCausalLM.from_pretrained(args.ov_model, ov_config=ov_config)
    print(f"runtime class: {type(ov_model).__name__}")

    # 1. vision features, one image
    image = test_image()
    inputs = build_inputs(processor, "Describe this image.", image)
    with torch.no_grad():
        ref_features = pt_model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"])
    ref_features = torch.cat(ref_features.pooler_output)
    ov_features = ov_model.get_vision_embeddings(inputs["pixel_values"], inputs["image_grid_thw"])
    print(f"image_grid_thw {inputs['image_grid_thw'].tolist()} -> {ov_features.shape[0]} image tokens")
    report("vision features", ov_features, ref_features, args.atol)

    # 2./3. language model
    long_text = " ".join(["The quick brown fox jumps over the lazy dog."] * 6)  # longer than the sliding window
    check_prompt("text", pt_model, ov_model, build_inputs(processor, long_text), args.decode_steps, args.atol)
    check_prompt("image", pt_model, ov_model, inputs, args.decode_steps, args.atol)

    if FAILURES:
        sys.exit(f"FAILED: {FAILURES}")
    print("all checks passed")


if __name__ == "__main__":
    main()
