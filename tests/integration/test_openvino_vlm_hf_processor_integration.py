"""OpenArc's hand-rolled VLM preprocessing against the installed (latest) transformers processors.

The only VLM tests that import transformers. They download the tiny checkpoints' JSON / template files (and, for
remote-code checkpoints, their processor code) at the revisions ``tests/tiny_vlm`` pins, and hold OpenArc to:

* the chat template: the same prompt text as ``apply_chat_template`` (text, media, tools, tool-call history);
* the token ids: exactly the processor's, media expansion included;
* the pixels and every other processor tensor both sides produce: integers exactly, floats within
  ``PIXEL_ATOL`` (transformers resizes with torchvision, OpenArc with PIL: a few 8-bit levels at the edges).

MiniCPM-V 2.6 / 4.5 and MiniCPM-o (remote code) are held to their own processors, in the transformers release they
were written for, by ``tests/tiny_vlm``; here only their templates are checked.
"""

from __future__ import annotations

import copy
import sys
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

transformers = pytest.importorskip("transformers")

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "unit"))

from vlm_hub import CASES, TINY_MODELS, case_id, media, preprocessor, request  # noqa: E402

PIXEL_ATOL = 4 / 255 + 1e-5  # four 8-bit levels after (x / 255 - 0.5) / 0.5
PIXEL_MEAN_ATOL = 2e-3
CLASSIC = {"minicpmv", "minicpmv4_5", "minicpmo"}
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather of a city.",
            "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
        },
    }
]


@lru_cache(maxsize=None)
def _processor(model: str):
    from huggingface_hub import snapshot_download

    tiny = TINY_MODELS[model]
    try:
        path = snapshot_download(tiny.repo_id, revision=tiny.revision, allow_patterns=["*.json", "*.jinja", "*.py", "*.txt"])
    except Exception as exc:
        pytest.skip(f"cannot fetch {tiny.repo_id}: {type(exc).__name__}")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            if model in CLASSIC:
                return transformers.AutoTokenizer.from_pretrained(path, trust_remote_code=True)
            return transformers.AutoProcessor.from_pretrained(path, trust_remote_code=tiny.trust_remote_code)
        except Exception as exc:  # remote code written for an older transformers
            pytest.skip(f"{model}'s remote processor does not load in transformers {transformers.__version__}: {exc!r}"[:300])


def _hf_template(model: str, messages, **kwargs) -> str:
    return _processor(model).apply_chat_template(copy.deepcopy(messages), tokenize=False, **kwargs)


# ================================================================================================ chat template
def _conversations(model: str):
    reasoning = "Rain later <tool_call> maybe."
    history = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "weather in Paris? <think>"},
        {
            "role": "assistant",
            "content": "Let me check.",
            "reasoning_content": reasoning,
            "thinking": reasoning,
            "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris"}}}],
        },
        {"role": "tool", "name": "get_weather", "content": '{"sky": "clear"}'},
        {"role": "assistant", "content": "Clear skies.", "reasoning_content": "Easy.", "thinking": "Easy."},
        {"role": "user", "content": "thanks"},
    ]
    out = {"text": ([{"role": "user", "content": "Describe this."}], {})}
    if "tools" in preprocessor(model).template.variables:
        out["tools"] = (history, {"tools": TOOLS})
    if model not in CLASSIC:
        for mode in ("image", "video", "both"):
            if mode in _modes(model):
                out[mode] = (media.request(mode)[0], {})
    return out


def _modes(model: str):
    return {c[1] for c in CASES if c[0] == model}


TEMPLATE_CASES = [(m, name) for m in TINY_MODELS for name in ("text", "tools", "image", "video", "both")]


@pytest.mark.parametrize("model,conversation", TEMPLATE_CASES, ids=[f"{m}-{c}" for m, c in TEMPLATE_CASES])
@pytest.mark.parametrize("add_generation_prompt", [True, False])
def test_chat_template_matches_hf(model, conversation, add_generation_prompt):
    cases = _conversations(model)
    if conversation not in cases:
        pytest.skip(f"{model} has no {conversation} conversation")
    messages, kwargs = cases[conversation]
    if not add_generation_prompt and messages[-1]["role"] != "assistant":
        messages = messages + [{"role": "assistant", "content": "Done."}]
    ours = preprocessor(model).render(copy.deepcopy(messages), add_generation_prompt=add_generation_prompt, **kwargs).visible
    assert ours == _hf_template(model, messages, add_generation_prompt=add_generation_prompt, **kwargs)


# ================================================================================================ ids and tensors
NATIVE_CASES = [c for c in CASES if c[0] not in CLASSIC]


@pytest.mark.parametrize("case", NATIVE_CASES, ids=[case_id(*c) for c in NATIVE_CASES])
def test_ids_and_processor_tensors_match_hf(case):
    model, mode, image_size, frames = case
    processor = _processor(model)
    pre = preprocessor(model)
    messages, images, videos = request(model, mode, image_size, frames)
    _, hf_images, hf_videos, metadata, _ = media.request(mode, image_size, frames)  # PIL images, frame lists
    ours = pre(messages, images=images, videos=videos)
    text = pre.render(messages).visible

    kwargs = {}
    if hf_images:
        kwargs["images"] = hf_images
    if hf_videos:
        kwargs.update(videos=hf_videos, video_metadata=metadata, do_sample_frames=False)
    bos = getattr(processor.tokenizer, "bos_token", None)
    # As apply_chat_template(tokenize=True): a template that writes the BOS itself gets no second one.
    add_special = not (bos and text.startswith(bos))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        hf = processor(text=[text], return_tensors="np", add_special_tokens=add_special, **kwargs)

    np.testing.assert_array_equal(ours.input_ids, np.asarray(hf["input_ids"]).reshape(-1), err_msg="token ids differ")
    shared = sorted(set(hf.keys()) & set(ours.features))
    if ours.jobs:
        assert any(k.startswith("pixel_values") for k in shared), f"no pixel tensor to compare: HF {sorted(hf.keys())}"
    for key in shared:
        theirs, mine = np.asarray(hf[key]), np.asarray(ours.features[key])
        assert theirs.shape == mine.shape, f"{key}: shape {mine.shape} != HF {theirs.shape}"
        if theirs.dtype.kind in "biu":
            np.testing.assert_array_equal(mine, theirs, err_msg=key)
        else:
            diff = np.abs(mine.astype(np.float64) - theirs.astype(np.float64))
            assert diff.max() <= PIXEL_ATOL, f"{key}: max abs diff {diff.max():.3g}"
            assert diff.mean() <= PIXEL_MEAN_ATOL, f"{key}: mean abs diff {diff.mean():.3g}"
