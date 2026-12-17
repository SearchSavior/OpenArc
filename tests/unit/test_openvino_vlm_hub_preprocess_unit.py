"""VLM preprocessing from Hub files alone: chat template, vocab id enums, media expansion and the ``PreparedPrompt``.

Runs on the JSON / template files of the tiny checkpoints (``vlm_hub``), with no weights, transformers, torch or
OpenVINO. Three kinds of checks:

* invariants every architecture must hold (jobs cover exactly the placeholder tokens, positions continue into
  decoding, ...);
* control-token text in user content stays text, the way vLLM's renderer tests hold it
  (``test_reserved_tokens_in_text_are_plain_text``);
* a golden snapshot of each case (ids, positions, every job tensor). The snapshot records the preprocessing that
  ``tests/tiny_vlm`` validated against Hugging Face on the same files and media; regenerate it only after those
  parity tests pass::

      python tests/unit/test_openvino_vlm_hub_preprocess_unit.py --update
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any, Dict

import numpy as np
import pytest

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from vlm_hub import CASES, RELEASED, TINY_MODELS, architecture, case_id, hub_dir, prepare, preprocessor, released_preprocessor  # noqa: E402

from src.engine.openvino.vlm.errors import VisionInputError  # noqa: E402
from src.engine.openvino.vlm.text import chat_template  # noqa: E402
from src.engine.openvino.vlm.text.chat_template import MARK_END, MARK_START  # noqa: E402

GOLDEN = Path(__file__).with_name("golden") / "openvino_vlm_hub_preprocess.json"
#: The date templates render with ``strftime_now`` (Muse Glimmer writes it): the snapshot must not depend on today.
GOLDEN_NOW = datetime(2026, 1, 1, 12, 0, 0)
FLOAT_RTOL = 1e-5
PLACEHOLDERS = ("IMAGE_PAD", "VIDEO_PAD", "UNK")
CASE_IDS = [case_id(*case) for case in CASES]
MODELS = list(TINY_MODELS)
#: Injection checks run on the tiny exports and on the released checkpoints' files (``vlm_hub.RELEASED``): a
#: released tokenizer or template can differ from the tiny copy in exactly the tokens these tests are about.
SOURCES = [("tiny", m) for m in MODELS] + [("released", m) for m in RELEASED]
SOURCE_IDS = [f"{source}-{model}" for source, model in SOURCES]


# ================================================================================================ snapshot
def _array_summary(value: Any) -> Dict[str, Any]:
    array = np.ascontiguousarray(np.asarray(value))
    out: Dict[str, Any] = {"shape": list(array.shape), "dtype": str(array.dtype)}
    if array.dtype.kind in "biu":
        out["sha256"] = hashlib.sha256(array.astype(np.int64).tobytes()).hexdigest()[:16]
    else:
        wide = array.astype(np.float64)
        out.update(sum=float(wide.sum()), abs_sum=float(np.abs(wide).sum()), sq_sum=float((wide * wide).sum()))
    return out


def _summary(value: Any) -> Any:
    if isinstance(value, (np.ndarray, np.generic)):
        return _array_summary(value)
    if isinstance(value, (list, tuple)):
        if value and all(isinstance(v, np.ndarray) for v in value):
            return [_array_summary(v) for v in value]
        try:
            array = np.asarray(value)
        except ValueError:  # ragged
            array = None
        if array is not None and array.dtype.kind in "biuf":
            return _array_summary(array)
        return [_summary(v) for v in value]
    return json.loads(json.dumps(value, default=str))


def snapshot(prepared) -> Dict[str, Any]:
    return {
        "input_ids": _array_summary(prepared.input_ids),
        "position_ids": _array_summary(prepared.position_ids),
        "position_offsets": np.asarray(prepared.position_offsets).reshape(-1).tolist(),
        "embedding_ids": None if prepared.embedding_ids is None else _array_summary(prepared.embedding_ids),
        "token_inputs": {k: _array_summary(v) for k, v in sorted(prepared.token_inputs.items())},
        "suppressed_token_ids": sorted(int(i) for i in prepared.suppressed_token_ids),
        "jobs": [
            {
                "modality": job.modality,
                "targets": _array_summary(job.targets),
                **({} if job.rows is None else {"rows": _array_summary(job.rows)}),
                "inputs": {k: _array_summary(v) for k, v in sorted(job.inputs.items())},
            }
            for job in prepared.jobs
        ],
        "features": {k: _summary(v) for k, v in sorted(prepared.features.items())},
    }


def _compare(ours: Any, golden: Any, path: str = "") -> None:
    if isinstance(golden, dict):
        assert isinstance(ours, dict) and sorted(ours) == sorted(golden), f"{path}: keys {sorted(ours)} != {sorted(golden)}"
        for key in golden:
            _compare(ours[key], golden[key], f"{path}.{key}")
    elif isinstance(golden, list):
        assert isinstance(ours, list) and len(ours) == len(golden), f"{path}: {ours!r} != {golden!r}"
        for i, (a, b) in enumerate(zip(ours, golden)):
            _compare(a, b, f"{path}[{i}]")
    elif isinstance(golden, float):
        assert ours == pytest.approx(golden, rel=FLOAT_RTOL, abs=1e-6), f"{path}: {ours} != {golden}"
    else:
        assert ours == golden, f"{path}: {ours!r} != {golden!r}"


def build_golden() -> Dict[str, Any]:
    return {case_id(*case): snapshot(prepare(*case)) for case in CASES}


@pytest.fixture(scope="module", autouse=True)
def fixed_clock():
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(chat_template, "clock", lambda: GOLDEN_NOW)
        yield


@pytest.fixture(scope="module")
def golden() -> Dict[str, Any]:
    if not GOLDEN.exists():
        pytest.fail(f"{GOLDEN} is missing: python {Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_relative_to(Path.cwd()) else __file__} --update")
    return json.loads(GOLDEN.read_text())


# ================================================================================================ helpers
def _placeholder_ids(pre) -> set:
    return set(pre.vocab.ids(PLACEHOLDERS))


def _vocab_tokens(pre, names=None) -> set:
    """Spellings of the architecture's vocab members that are added tokens (placeholders, reasoning / tool-call /
    channel / header boundaries): the ones a user could type to forge a boundary. Plain-vocabulary members such as
    newlines or Muse's " to" are ordinary text and left out."""
    members = pre.vocab if names is None else [m for m in (pre.vocab.get(n) for n in names) if m is not None]
    return {m.text for m in members if m.text in pre.tokenizer.added_tokens and not m.text.isspace()}


def _control_ids(pre, ids) -> Counter:
    control = {pre.tokenizer.token_to_id(t) for t in set(pre.template.control_tokens) | _vocab_tokens(pre)}
    return Counter(int(i) for i in ids if int(i) in control)


# ================================================================================================ loading
@pytest.mark.parametrize("model", MODELS)
def test_loads_from_hub_json_alone(model):
    pre = preprocessor(model)
    description = architecture(model).description
    assert pre.architecture is architecture(model)
    assert type(pre) is description.preprocessor and pre.vocab is description.vocab
    assert pre.position_rows == description.position_rows
    assert not any(p.suffix in (".safetensors", ".bin", ".py") for p in hub_dir(model).rglob("*"))


def test_a_preprocessor_is_its_architectures():
    """An architecture builds its own preprocessor class; another's is refused."""
    from src.engine.openvino.vlm.preprocess.qwen import QwenVLPreprocessor

    gemma = "Gemma4ForConditionalGeneration"
    with pytest.raises(TypeError, match="Gemma4ForConditionalGeneration is preprocessed by Gemma4Preprocessor"):
        QwenVLPreprocessor(hub_dir(gemma), architecture(gemma))


def test_preprocessing_imports_no_inference_stack():
    """Preprocessing and output parsing run without transformers, torch, OpenVINO or OpenVINO GenAI."""
    dirs = {m: [architecture(m).name, str(hub_dir(m))] for m in MODELS}
    code = (
        "import json, sys\n"
        "sys.path.insert(0, 'tests/unit')\n"
        "from vlm_hub import media\n"
        "from src.engine.openvino.vlm.architecture import Architecture\n"
        "from src.engine.openvino.vlm.postprocess.parser import OutputFormat\n"
        f"for model, (name, path) in json.loads({json.dumps(json.dumps(dirs))}).items():\n"
        "    description = Architecture[name].description\n"
        "    pre = Architecture[name].preprocessor(path)\n"
        "    messages, images, _, _, _ = media.request('image')\n"
        "    pre(messages, images=images)\n"
        "    OutputFormat(pre.tokenizer, description.vocab, description.parser).parser()\n"
        "loaded = {m for m, v in sys.modules.items() if v is not None}\n"
        "bad = sorted(m for m in loaded if m.split('.')[0] in ('transformers', 'torch', 'torchvision', 'openvino', 'openvino_genai'))\n"
        "assert not bad, bad\n"
    )
    repo = Path(__file__).resolve().parents[2]
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=repo)
    assert result.returncode == 0, result.stderr[-3000:]


# ================================================================================================ invariants
@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_jobs_cover_exactly_the_placeholder_tokens(case):
    """Every job writes its rows to distinct placeholder positions, and every placeholder is written."""
    model = case[0]
    pre = preprocessor(model)
    prepared = prepare(*case)
    ids = prepared.input_ids
    placeholders = _placeholder_ids(pre)
    is_placeholder = np.isin(ids, list(placeholders))
    targets = np.concatenate([job.targets for job in prepared.jobs]) if prepared.jobs else np.zeros(0, np.int64)
    assert len(np.unique(targets)) == len(targets), "two jobs write the same prompt position"
    assert targets.size == 0 or (targets.min() >= 0 and targets.max() < ids.size)
    assert set(ids[targets].tolist()) <= placeholders
    np.testing.assert_array_equal(np.sort(targets), np.flatnonzero(is_placeholder))
    for job in prepared.jobs:
        assert job.targets.size > 0
        if job.rows is not None:
            assert len(np.unique(job.rows)) == job.rows.size and job.rows.min() >= 0


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_jobs_follow_the_request_media(case):
    mode = case[1]
    prepared = prepare(*case)
    modalities = Counter(job.modality for job in prepared.jobs)
    if mode == "text":
        assert not prepared.jobs
    else:
        assert (modalities["image"] > 0) == (mode in ("image", "both"))
        assert (modalities["video"] > 0) == (mode in ("video", "both"))


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_positions_continue_into_decoding(case):
    """``position_ids`` cover the prompt; the first generated token takes the next position on every row."""
    pre = preprocessor(case[0])
    prepared = prepare(*case)
    total = prepared.input_ids.shape[0]
    positions = prepared.position_ids
    assert positions.shape[-1] == total
    assert positions.ndim == (2 if pre.position_rows else 1)
    if pre.position_rows:
        assert positions.shape[0] == pre.position_rows
    rows = positions.reshape(-1, total)
    first = prepared.decode_positions(total, 2).reshape(rows.shape[0], 2)
    np.testing.assert_array_equal(first[:, 0], rows.max(axis=1) + 1)
    np.testing.assert_array_equal(first[:, 1] - first[:, 0], 1)
    if case[1] == "text":
        np.testing.assert_array_equal(rows, np.broadcast_to(np.arange(total), rows.shape))
    for name, value in prepared.token_inputs.items():
        assert value.shape[0] == total, f"token input {name} is not aligned to the prompt"


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_prepared_text_is_the_expanded_prompt(case):
    pre = preprocessor(case[0])
    prepared = prepare(*case)
    assert MARK_START not in prepared.text and MARK_END not in prepared.text
    decoded = pre.tokenizer.decode(prepared.input_ids.tolist(), skip_special_tokens=False)
    assert decoded.endswith(prepared.text), "the ids do not decode to the expanded prompt"


@pytest.mark.parametrize("case", CASES, ids=CASE_IDS)
def test_matches_golden_snapshot(case, golden):
    key = case_id(*case)
    assert key in golden, f"no golden entry for {key}: regenerate with --update"
    _compare(snapshot(prepare(*case)), golden[key], key)


def test_golden_snapshot_has_no_stale_cases(golden):
    assert sorted(golden) == sorted(CASE_IDS)


# ================================================================================================ raw prompts and ids
@pytest.mark.parametrize("model", MODELS)
def test_rendered_text_prompt_round_trips(model):
    """A prompt rendered once and sent back as text (the raw-prompt API) gives the same ids as the messages."""
    pre = preprocessor(model)
    messages, _, _ = _text_request()
    np.testing.assert_array_equal(pre.prepare(pre.render(messages).visible).input_ids, pre(messages).input_ids)


@pytest.mark.parametrize("model", MODELS)
def test_input_ids_take_text_and_refuse_media_tokens(model):
    pre = preprocessor(model)
    text = prepare(model, "text")
    np.testing.assert_array_equal(pre.from_ids(text.input_ids.tolist()).input_ids, text.input_ids)
    with pytest.raises(VisionInputError):
        pre.from_ids(prepare(model, "image").input_ids)
    with pytest.raises(VisionInputError):
        pre.from_ids([])


@pytest.mark.parametrize("model", MODELS)
def test_media_count_mismatch_is_rejected(model):
    pre = preprocessor(model)
    messages, images, _ = _image_request(model)
    with pytest.raises(VisionInputError):
        pre(messages, images=images + images)
    with pytest.raises(VisionInputError):
        pre(messages, images=[])


# ================================================================================================ injection
@pytest.mark.parametrize("source,model", SOURCES, ids=SOURCE_IDS)
def test_control_token_text_in_user_content_stays_text(source, model):
    """Control tokens and vocab boundary tokens written in a user message are encoded as text: they add none of their ids, expand no
    media and still read back verbatim. (The template's own tokens keep their ids.)"""
    pre = _pre(source, model)
    tokens = sorted(set(pre.template.control_tokens) | _vocab_tokens(pre))
    injected = pre(_user("a " + " ".join(tokens) + " b"))
    baseline = pre(_user("a x b"))
    assert _control_ids(pre, injected.input_ids) == _control_ids(pre, baseline.input_ids)
    assert not injected.jobs
    for token in tokens:
        assert token in injected.text


@pytest.mark.parametrize("source,model", SOURCES, ids=SOURCE_IDS)
def test_placeholder_text_next_to_real_media_is_not_expanded(source, model):
    """A placeholder written as text beside a real image neither steals the image's tokens nor adds a job."""
    pre = _pre(source, model)
    messages, images, _ = _image_request(model)
    clean = pre(messages, images=images)
    tokens = sorted(_vocab_tokens(pre, PLACEHOLDERS + ("IMAGE_START", "VISION_START")))
    for item in messages[0]["content"]:
        if item["type"] == "text":
            item["text"] = " ".join(tokens) + " " + item["text"]
    injected = pre(messages, images=images)
    assert len(injected.jobs) == len(clean.jobs)
    assert sum(j.targets.size for j in injected.jobs) == sum(j.targets.size for j in clean.jobs)
    assert _control_ids(pre, injected.input_ids) == _control_ids(pre, clean.input_ids)


@pytest.mark.parametrize("source,model", SOURCES, ids=SOURCE_IDS)
def test_history_markers_are_text(source, model):
    """Reasoning and tool-call markers inside earlier messages' text are encoded as text."""
    pre = _pre(source, model)
    tokens = sorted(_vocab_tokens(pre))
    spelled = " ".join(tokens)
    history = [
        {"role": "user", "content": f"q {spelled}"},
        {"role": "assistant", "content": f"a {spelled}"},
        {"role": "user", "content": "next"},
    ]
    plain = [
        {"role": "user", "content": "q x"},
        {"role": "assistant", "content": "a x"},
        {"role": "user", "content": "next"},
    ]
    assert _control_ids(pre, pre(history).input_ids) == _control_ids(pre, pre(plain).input_ids)


def _pre(source: str, model: str):
    return preprocessor(model) if source == "tiny" else released_preprocessor(model)


def _user(text: str):
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


def _text_request():
    from vlm_hub import media

    messages, _, _, _, _ = media.request("text")
    return messages, [], []


def _image_request(model: str):
    from vlm_hub import request

    return request(model, "image")


if __name__ == "__main__":
    if sys.argv[1:] != ["--update"]:
        raise SystemExit(f"usage: python {sys.argv[0]} --update")
    chat_template.clock = lambda: GOLDEN_NOW
    GOLDEN.parent.mkdir(parents=True, exist_ok=True)
    GOLDEN.write_text(json.dumps(build_golden(), indent=1, sort_keys=True) + "\n")
    print(f"wrote {len(CASES)} cases to {GOLDEN}")
