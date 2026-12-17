"""Hugging Face torch reference for the tiny-model parity tests.

Runs inside a fixture's export venv (``<fixtures>/venvs/transformers-<v>``), so the reference uses the same
transformers / remote code the IR was exported with:

    python hf_reference.py REQUEST.json OUT.npz

``REQUEST.json``: ``model_dir`` (HF checkpoint), ``processor_dir`` (the export), ``text`` (rendered prompt),
``mode``, ``image_size``, ``frames``, ``new_tokens``, ``trust_remote_code``, ``manual`` (recompute greedy loop for
models whose ``generate`` rejects ``min_new_tokens`` / ``output_logits``), ``suppress`` (token ids masked in that
loop), ``features`` (an ``.npz`` of OpenArc's preprocessed tensors; a list ``k`` is stored as ``k.0``, ``k.1``...).

The HF processor still builds the batch (it knows every keyword the model wants), then each of its tensors that
OpenArc also produced is replaced by OpenArc's, so the reference runs the model on exactly the runtime's inputs.
Writes ``input_ids`` (the processor's), the greedy ``tokens``, the first-step ``logits`` and ``replaced`` (the
batch keys taken from OpenArc).
"""

import json
import sys

import numpy as np
import torch

from media import request as build_request


def load_features(path):
    if not path:
        return {}
    data = np.load(path)
    out, lists = {}, {}
    for key in data.files:
        name, _, index = key.partition(".")
        if index:
            lists.setdefault(name, {})[int(index)] = data[key]
        else:
            out[name] = data[key]
    for name, items in lists.items():
        out[name] = [items[i] for i in sorted(items)]
    return out


def replace_ids(batch, req, config):
    """Run on OpenArc's ``input_ids`` when the venv's processor expands the prompt differently (an older transformers
    release); the per-token tensors the processor derives from the ids are rebuilt to match."""
    ours = req.get("input_ids")
    if ours is None or batch["input_ids"][0].tolist() == list(ours):
        return False
    ids = torch.tensor([ours], dtype=batch["input_ids"].dtype)
    batch["input_ids"] = ids
    if "attention_mask" in batch:
        batch["attention_mask"] = torch.ones_like(ids)
    for key in ("mm_token_type_ids", "token_type_ids"):
        if key in batch:
            types = torch.zeros_like(ids)
            for value, name in ((1, "image_token_id"), (2, "video_token_id")):
                token = config.get(name, (config.get("text_config") or {}).get(name))
                if token is not None:
                    types[ids == int(token)] = value
            batch[key] = types
    return True


def replace_features(batch, ours):
    """Swap in OpenArc's tensors where the processor made the same tensor (same key, same shape). OpenArc follows the
    latest transformers' layout; an older export venv may batch the same values differently (Gemma 4 videos:
    ``[videos, frames, ...]`` in 5.15, ``[frames, ...]`` in 5.27), which is reshaped when only the layout differs."""
    replaced = []
    for key, value in ours.items():
        theirs = batch.get(key)
        if isinstance(value, list) or not isinstance(theirs, torch.Tensor):
            continue
        mine = torch.from_numpy(np.ascontiguousarray(value))
        if tuple(mine.shape) != tuple(theirs.shape):
            if mine.numel() != theirs.numel() or tuple(mine.shape[-2:]) != tuple(theirs.shape[-2:]):
                raise SystemExit(f"{key}: OpenArc shape {tuple(mine.shape)}, processor {tuple(theirs.shape)}")
            mine = mine.reshape(theirs.shape)
        batch[key] = mine.to(theirs.dtype)
        replaced.append(key)
    return replaced


def greedy(step, ids, new_tokens, suppress):
    seq, tokens, first = ids[None], [], None
    with torch.no_grad():
        for _ in range(new_tokens):
            logits = step(seq).float()
            if first is None:
                first = logits.clone()
            logits[suppress] = -float("inf")
            token = int(logits.argmax())
            tokens.append(token)
            seq = torch.cat([seq, torch.tensor([[token]])], dim=1)
    return tokens, first


def native(req, images, videos, metadata, replaced):
    from transformers import AutoModelForImageTextToText, AutoProcessor

    trc = req["trust_remote_code"]
    processor = AutoProcessor.from_pretrained(req["processor_dir"], trust_remote_code=trc)
    kwargs = {}
    if images:
        kwargs["images"] = images
    if videos:
        kwargs.update(videos=videos, do_sample_frames=False, video_metadata=metadata)
    if kwargs:
        batch = processor(text=[req["text"]], return_tensors="pt", **kwargs)
    else:
        batch = processor.tokenizer([req["text"]], return_tensors="pt", add_special_tokens=False)
    replaced += replace_features(batch, load_features(req.get("features")))
    if replace_ids(batch, req, json.loads(open(f"{req['model_dir']}/config.json").read())):
        replaced.append("input_ids")
    model = AutoModelForImageTextToText.from_pretrained(req["model_dir"], dtype=torch.float32, trust_remote_code=trc).eval()
    ids = batch["input_ids"][0]
    if req["manual"]:
        extra = {k: v for k, v in batch.items() if k not in ("input_ids", "attention_mask")}
        tokens, first = greedy(
            lambda seq: model(input_ids=seq, attention_mask=torch.ones_like(seq), **extra).logits[0, -1], ids, req["new_tokens"], req["suppress"]
        )
        return ids, tokens, first
    with torch.no_grad():
        out = model.generate(
            **batch, max_new_tokens=req["new_tokens"], min_new_tokens=req["new_tokens"], do_sample=False, output_logits=True, return_dict_in_generate=True
        )
    return ids, out.sequences[0, ids.shape[0] :].tolist(), out.logits[0][0].float()


def main(request_path, out_path):
    req = json.loads(open(request_path).read())
    _, images, videos, metadata, _ = build_request(req["mode"], tuple(req["image_size"]), req["frames"])
    replaced = []
    ids, tokens, first = native(req, images, videos, metadata, replaced)
    np.savez(out_path, input_ids=np.asarray(ids), tokens=np.asarray(tokens), logits=first.numpy(), replaced=np.asarray(replaced, dtype=str))


if __name__ == "__main__":
    main(*sys.argv[1:3])
