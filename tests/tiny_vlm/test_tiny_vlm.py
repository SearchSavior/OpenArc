"""Tiny-model tests of the genai-free VLM runtime on CPU, against Hugging Face torch.

The reference model runs on OpenArc's own preprocessed tensors (``hf_reference.py`` swaps them into the HF
processor's batch), so these tests hold the runtime to torch; the preprocessing itself is held to transformers by
``tests/integration``. The prompt's token ids must still match the export venv's processor exactly.

Opt-in (not in the default ``testpaths``)::

    python tests/tiny_vlm/build_fixtures.py          # once: tiny checkpoints, optimum-intel IRs, export venvs
    pytest tests/tiny_vlm

Every model runs in f32 so the OpenVINO results can be held to the reference. The reference runs in the
fixture's own export venv (``hf_reference.py``), i.e. with the transformers / remote code that produced the IR:
Hugging Face changes model behaviour between versions (for example Muse Glimmer's non-square position table
after 5.15), and the IR follows its exporter. Tests skip when a fixture or venv is missing.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
from pathlib import Path
from unittest import mock

import numpy as np
import pytest

from build_fixtures import TINY_MODELS, fixtures_dir
from media import request

from src.engine.openvino.model_desc import ArcModelDesc, UnsupportedModelError
from src.engine.openvino.pipeline import VLMPipeline
from src.engine.openvino.preprocess.media import Video

F32 = {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"}
NEW_TOKENS = 6
LOGITS_RTOL = 1e-4  # observed worst case 1.3e-5 (muse_glimmer image)

ALL_MODES = ("text", "image", "video", "both")
MODES = {m: ALL_MODES for m in TINY_MODELS}
MANUAL = {"Lfm3OmniForConditionalGeneration"}  # remote generate() rejects min_new_tokens / output_logits
# The export venv's processor expands these prompts the way its older transformers release did (Qwen3-VL / Qwen3.5
# videos: an extra <|vision_start|> per video). OpenArc follows the latest release (tests/integration checks it);
# the reference then runs on OpenArc's ids.
ID_DRIFT = {
    (m, mode)
    for m in ("Qwen3VLForConditionalGeneration", "Qwen3_5ForConditionalGeneration", "Qwen3_5MoeForConditionalGeneration")
    for mode in ("video", "both")
}
SLICED = ("MiniCPMV4_7ForConditionalGeneration",)

ROOT = fixtures_dir()
_PIPELINES: dict = {}


def _ov_dir(model: str) -> Path:
    path = ROOT / "ov" / model
    if not (path / "openvino_language_model.xml").exists():
        pytest.skip(f"tiny fixture {model} not built (python tests/tiny_vlm/build_fixtures.py {model})")
    return path


def _desc(model: str) -> ArcModelDesc:
    return ArcModelDesc.named(TINY_MODELS[model].desc_name)


def _pipeline(model: str, **kwargs) -> VLMPipeline:
    key = (model, tuple(sorted(kwargs.items())))
    if key not in _PIPELINES:
        # 4096 tokens, not the tiny config's own limit: these pipelines stay loaded together, and some tiny configs
        # declare fewer tokens (512) than a sliced-image prompt holds, which torch runs regardless.
        kwargs.setdefault("max_model_len", 4096)
        with mock.patch.dict(os.environ, {"OPENARC_ALLOW_LONG_MAX_MODEL_LEN": "1"}):
            _PIPELINES[key] = VLMPipeline(_ov_dir(model), _desc(model), "CPU", F32, **kwargs)
    return _PIPELINES[key]


def _inputs(pipe: VLMPipeline, mode: str, image_size=(96, 128), frames=4):
    """(rendered prompt as the HF processor takes it, OpenArc's prepared prompt)."""
    messages, images, videos, metadata, _ = request(mode, image_size, frames)
    text = pipe.preprocessor.render(messages).visible
    videos = [Video.of(v, m) for v, m in zip(videos, metadata or [])]
    return text, pipe.prepare(messages, images=images, videos=videos)


def _first_logits(pipe: VLMPipeline, prepared) -> np.ndarray:
    return pipe.prefill(pipe.embed(prepared))[-1]


def _save_features(prepared, path: Path) -> Path:
    arrays = {}
    for key, value in prepared.features.items():
        if isinstance(value, list) and value and isinstance(value[0], np.ndarray):
            arrays.update({f"{key}.{i}": v for i, v in enumerate(value)})
        elif isinstance(value, np.ndarray):
            arrays[key] = value
    np.savez(path, **arrays)
    return path


def _greedy(pipe: VLMPipeline, inputs):
    return pipe.generate(inputs, pipe.generation_config(max_new_tokens=NEW_TOKENS, do_sample=False, ignore_eos=True)).token_ids


def _reference(model, pipe, text, prepared, mode, image_size, frames, tmp_path):
    version = TINY_MODELS[model].transformers
    python = ROOT / "venvs" / f"transformers-{version}" / "bin" / "python"
    if not python.exists():
        pytest.skip(f"export venv transformers-{version} missing")
    req = {
        "model_dir": str(ROOT / "hf" / model),
        "processor_dir": str(ROOT / "ov" / model),
        "text": text,
        "mode": mode,
        "image_size": list(image_size),
        "frames": frames,
        "new_tokens": NEW_TOKENS,
        "trust_remote_code": TINY_MODELS[model].trust_remote_code,
        "manual": model in MANUAL,
        "suppress": sorted(int(i) for i in prepared.suppressed_token_ids),
        "features": str(_save_features(prepared, tmp_path / "features.npz")),
        "input_ids": prepared.input_ids.tolist(),
    }
    request_path, out_path = tmp_path / "request.json", tmp_path / "reference.npz"
    request_path.write_text(json.dumps(req))
    script = Path(__file__).with_name("hf_reference.py")
    result = subprocess.run([str(python), str(script), str(request_path), str(out_path)], capture_output=True, text=True, cwd=script.parent)
    assert result.returncode == 0, result.stderr[-4000:]
    return np.load(out_path)


def _assert_parity(model, mode, tmp_path, image_size=(96, 128), frames=4):
    pipe = _pipeline(model)
    text, inputs = _inputs(pipe, mode, image_size, frames)
    ref = _reference(model, pipe, text, inputs, mode, image_size, frames, tmp_path)
    if (model, mode) in ID_DRIFT:
        assert "input_ids" in ref["replaced"], "the venv processor now agrees with OpenArc; drop the ID_DRIFT entry"
    else:
        np.testing.assert_array_equal(inputs.input_ids, ref["input_ids"], err_msg="prompt tokenization differs from the HF processor")
    if inputs.jobs:
        assert any(k.startswith("pixel_values") for k in ref["replaced"]), "the reference did not take OpenArc's pixels"
    logits = _first_logits(pipe, inputs)
    scale = float(np.abs(ref["logits"]).max())
    rel = float(np.abs(logits - ref["logits"]).max()) / max(scale, 1e-9)
    assert rel < LOGITS_RTOL, f"first-step logits differ: relative {rel:.2e}"
    assert _greedy(pipe, inputs) == ref["tokens"].tolist()


PARITY_CASES = [(m, mode) for m in TINY_MODELS for mode in MODES[m]]


@pytest.mark.parametrize("model,mode", PARITY_CASES, ids=[f"{m}-{mode}" for m, mode in PARITY_CASES])
def test_parity_with_hf(model, mode, tmp_path):
    _assert_parity(model, mode, tmp_path)


@pytest.mark.parametrize("model", SLICED)
def test_parity_with_hf_sliced_image(model, tmp_path):
    """A 600x900 image: MiniCPM-V slices it into a source crop plus a grid of differently sized crops."""
    _assert_parity(model, "image", tmp_path, image_size=(600, 900))


def _another(model: str) -> ArcModelDesc:
    """A definition whose graphs no tiny export of ``model`` matches."""
    own = _desc(model)
    return ArcModelDesc.Gemma4ForConditionalGeneration if own is ArcModelDesc.Qwen3VLForConditionalGeneration else ArcModelDesc.Qwen3VLForConditionalGeneration


@pytest.mark.parametrize("model", list(TINY_MODELS))
def test_the_checkpoints_model_type_selects_the_definition_its_export_validates_under(model):
    """config.json's ``model_type`` (what the model is registered as) selects the definition the graphs then pass."""
    hf_config = json.loads((ROOT / "hf" / model / "config.json").read_text())
    assert ArcModelDesc.of(hf_config["model_type"]) is _desc(model)
    pipe = _pipeline(model)
    assert pipe.desc is _desc(model)
    assert not pipe.desc.differences(pipe.signature)


@pytest.mark.parametrize("model", list(TINY_MODELS))
def test_an_export_registered_as_another_model_is_refused_on_its_config(model):
    other = _another(model)
    with pytest.raises(UnsupportedModelError, match=rf"config.json is not a {other.model_type.value} \({other.name}\) checkpoint's: model_type is '{_desc(model).model_type.value}'"):
        VLMPipeline(_ov_dir(model), other, "CPU", F32)


@pytest.mark.parametrize("model", list(TINY_MODELS))
def test_graphs_that_disagree_with_their_config_are_refused_with_what_they_look_like(model, tmp_path):
    """An export whose config.json claims another model: the graphs refuse it and name the model they match."""
    other = _another(model)
    for path in _ov_dir(model).iterdir():
        (tmp_path / path.name).symlink_to(path)
    config = json.loads((tmp_path / "config.json").read_text())
    (tmp_path / "config.json").unlink()
    (tmp_path / "config.json").write_text(json.dumps({**config, "model_type": other.model_type.value, "architectures": [other.name]}))
    own = re.escape(_desc(model).model_type.value)
    with pytest.raises(UnsupportedModelError, match=rf"This export is not {other.model_type.value} \({other.name}\): .*It looks like a .*\b{own}\b"):
        VLMPipeline(tmp_path, other, "CPU", F32)


@pytest.mark.parametrize("model", list(TINY_MODELS))
def test_chunked_prefill_and_cache_growth_match_one_shot(model):
    """7-token prefill chunks give the one-shot result."""
    mode = MODES[model][-1]
    whole = _pipeline(model)
    _, inputs = _inputs(whole, mode)
    chunked = _pipeline(model, prefill_chunk=7)
    a, b = _first_logits(whole, inputs), _first_logits(chunked, inputs)
    scale = float(np.abs(a).max())
    assert float(np.abs(a - b).max()) / max(scale, 1e-9) < LOGITS_RTOL
    assert _greedy(whole, inputs) == _greedy(chunked, inputs)


def test_engine_imports_without_genai():
    code = (
        "import sys; sys.modules['openvino_genai'] = None\n"
        "import src.engine.openvino.engine, src.engine.streaming as s\n"
        "assert not s.HAVE_GENAI\n"
        "assert 'openvino_genai' not in [m for m, v in sys.modules.items() if v is not None]\n"
    )
    repo = Path(__file__).resolve().parents[2]
    result = subprocess.run([__import__("sys").executable, "-c", code], capture_output=True, text=True, cwd=repo)
    assert result.returncode == 0, result.stderr[-2000:]
