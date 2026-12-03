"""OpenArc's System One pipeline against d1's own reference outputs (tests/data/d1/golden_*.json).

Prompts (packed rows, answer slots, readout tokens), reads (state positions), media (markup and patches), answers
(every type, through each checkpoint's calibration), span search and parsing match what the checkpoints' own code
produces at the golden revision.
"""

import hashlib
import json

import numpy as np
import pytest

from d1_support import MODELS, golden, materialize, require_checkpoint
from src.engine.openvino.d1 import answers as A
from src.engine.openvino.d1 import media as M
from src.engine.openvino.d1 import parsing
from src.engine.openvino.d1 import prompt as P
from src.engine.openvino.d1.tokenizer import D1Tokenizer
from src.server.schemas.modeling.contract_d1 import (
    BoxesQuestion,
    BoxQuestion,
    ChoiceQuestion,
    NumberQuestion,
    ScoreQuestion,
    SystemOneInput,
)


class Checkpoint:
    """A checkpoint's prompt machinery, without its graphs."""

    def __init__(self, name: str):
        folder = require_checkpoint(name)
        self.config = json.loads((folder / "config.json").read_text())
        self.tok = D1Tokenizer.from_dir(folder)
        self.settings = P.Settings.from_config(self.config)
        self.vocab = P.Vocabulary(self.tok, self.settings)
        self.media = M.MediaSettings.from_dir(folder)
        self.logmel = M.LogMel(self.media.audio) if self.media.audio else None
        self.calibration = A.Calibration.load(folder / "calibration.json")


@pytest.fixture(scope="module", params=list(MODELS))
def ckpt(request):
    return Checkpoint(request.param), golden(request.param)


def sha(values) -> str:
    return hashlib.sha256(json.dumps(list(map(int, values))).encode()).hexdigest()[:16]


def question(raw: dict):
    return SystemOneInput.model_validate({"questions": {"q": materialize(raw)}}).questions["q"]


def media_items(c: Checkpoint, request: SystemOneInput) -> list[M.MediaItem]:
    items = [M.image_item(M.open_image(M.decode(x)[1]), c.media) for x in request.images]
    for v in request.videos:
        items.append(M.video_item([M.open_image(M.decode(f)[1]) for f in v.frames], v.fps, c.media))
    items += [M.audio_item(*M.read_audio(M.decode(x)[1]), c.media, c.logmel) for x in request.audio]
    return items


# --------------------------------------------------------------------------- #
# prompts
# --------------------------------------------------------------------------- #


def test_prompts_pack_like_the_reference(ckpt):
    c, g = ckpt
    for case in g["prompts"]:
        request = SystemOneInput.model_validate(materialize(case["request"]))
        items = media_items(c, request)
        prefix = P.prefix_text(c.tok, request.state, "".join(i.markup for i in items))
        suffixes, offsets = [], []
        for q in request.questions.values():
            text, slots = P.suffix(c.vocab, q)
            if not isinstance(q.instructions, str):
                clip = M.decode(q.instructions.input_audio.data)[1]
                text = text.replace(P.SPOKEN, M.audio_item(*M.read_audio(clip), c.media, c.logmel).markup)
            suffixes.append(text)
            offsets.append(slots)
        qs, size = list(request.questions), c.settings.set_size
        rows = [P.pack(c.tok, prefix, suffixes[k:k + size], P.question_header(request.state), offsets[k:k + size])
                for k in range(0, len(qs), size)]
        expected = case["rows"]
        assert len(rows) == len(expected), case["request"]["questions"].keys()
        for (ids, state, question_ids, ends, _, _), want in zip(rows, expected):
            assert (len(ids), state, ends) == (want["length"], want["state_length"], want["ends"])
            assert sha(ids) == want["ids_sha"] and sha(question_ids) == want["question_sha"]


def test_answer_slots_read_the_reference_tokens(ckpt):
    c, g = ckpt
    for case in g["readouts"]:
        slots = P.slots(c.vocab, question(case["question"]))
        assert len(slots) == len(case["slots"]), case["question"]
        for slot, want in zip(slots, case["slots"]):
            if want["kind"] == "pointer":
                assert isinstance(slot, P.Pointer)
            else:
                groups = [list(gr) for gr in slot.groups]
                assert (len(groups), hashlib.sha256(json.dumps(groups).encode()).hexdigest()[:16]) == (
                    want["count"], want["groups_sha"])


def test_reads_point_at_the_reference_state_positions(ckpt):
    c, g = ckpt
    for case in g["state_positions"]:
        q = question(case["question"])
        prefix = P.prefix_text(c.tok, case["state"])
        text = prefix + P.suffix(c.vocab, q)[0]
        ids, offsets = c.tok.encode_offsets(text)
        positions = P.state_positions(c.tok, case["state"], prefix, text, offsets)
        assert "".join("1" if v else "0" for v in positions.pointer_mask) == case["mask"]
        for first, last, cap, want in case["reads"]:
            assert positions.read(first, last, cap) == {k: (list(v) if isinstance(v, tuple) else v) for k, v in want.items()}


def test_option_codes_fall_back_past_26_options(ckpt):
    c, _ = ckpt
    labels = tuple(f"o{i}" for i in range(60))
    codes = [code for code, _ in c.vocab.aliases(labels)]
    ids = [tid for _, tid in c.vocab.aliases(labels)]
    assert len(set(ids)) == 60 and codes[:3] == ["A", "B", "C"]


# --------------------------------------------------------------------------- #
# media
# --------------------------------------------------------------------------- #


def test_media_match_the_reference_processors(ckpt):
    c, g = ckpt
    want = g["media"]
    image = M.image_item(M.open_image(M.decode(materialize(want["image"]["file"]))[1]), c.media)
    video = M.video_item([M.open_image(M.decode(materialize(f))[1]) for f in want["video"]["frames"]],
                         want["video"]["fps"], c.media)
    for item, ref in ((image, want["image"]), (video, want["video"])):
        assert item.markup == ref["markup"]
        assert list(item.inputs.shape) == ref["shape"]
        # PIL and torchvision bicubic differ by a level of 255 at a few pixels; patch order is exact
        np.testing.assert_allclose(item.inputs.mean(-1).ravel(), ref["patch_mean"], atol=2e-3)
        np.testing.assert_allclose(item.inputs.std(-1).ravel(), ref["patch_std"], atol=2e-3)
    for ref in want.get("audio", []):
        item = M.audio_item(*M.read_audio(M.decode(materialize(ref["file"]))[1]), c.media, c.logmel)
        assert item.markup == ref["markup"] and list(item.inputs.shape[1:]) == ref["shape"]
        np.testing.assert_allclose(item.inputs[0].mean(0), ref["frame_mean"], atol=2e-3)
        np.testing.assert_allclose(item.inputs[0].mean(1), ref["mel_mean"], atol=2e-3)


# --------------------------------------------------------------------------- #
# answers
# --------------------------------------------------------------------------- #


def gaussian(n: int, mean: float, sigma: float) -> list[float]:
    """make_golden.py's edge distributions."""
    x = np.exp(-0.5 * ((np.arange(n) - mean) / sigma) ** 2) + 1e-9
    return (x / x.sum()).tolist()


def answer(c: Checkpoint, q, probs, context: str, options: dict) -> dict:
    """A golden case's probabilities through OpenArc's answers, as the pipeline routes each type."""
    if P.is_read(q):
        return A.read_answer(q.type, getattr(q, "unit", None), probs, context, c.calibration)
    if isinstance(q, NumberQuestion):
        return A.estimate_answer(P.estimate_grid(q), q.unit, probs, c.calibration)
    if isinstance(q, BoxQuestion):
        return A.box_answer(probs, c.calibration, c.settings.box_edges)
    if isinstance(q, BoxesQuestion):
        return A.boxes_answer(probs, c.calibration, c.settings.box_edges)
    if isinstance(q, ChoiceQuestion) and q.multiple:
        return A.multiple_answer(q.criteria, probs, c.calibration)
    if isinstance(q, ChoiceQuestion):
        return A.choice_answer(q.criteria, probs, options.get("abstain_below"))
    if isinstance(q, ScoreQuestion):
        return A.score_answer(q.criteria, probs, options.get("score_readout", "median"))
    return A.noul_answer(probs)


def test_answers_match_the_reference_for_every_type(ckpt):
    c, g = ckpt
    for case in g["answers"]:
        probs = case.get("probs")
        if probs is None:
            probs = [s for yes, edges in case["boxes"] for s in [[yes, 1 - yes]] +
                     [gaussian(case["bins"], m * case["bins"], sd) for m, sd in edges]]
        got = answer(c, question(case["question"]), probs, case["context"], case["options"])
        assert close(json.loads(json.dumps(got)), case["answer"]), (case["question"], got, case["answer"])


def close(a, b, tol: float = 1e-9) -> bool:
    """Equal structures, floats within `tol`."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k], tol) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return isinstance(a, (int, float)) and isinstance(b, (int, float)) and abs(a - b) <= tol * max(1, abs(b))
    return a == b and type(a) is type(b)


def test_spans_match_the_reference(ckpt):
    _, g = ckpt
    for case in g["spans"]:
        logits = np.asarray(case["logits"])
        span, found = A.best_span(logits, case["cap"])
        assert list(span) == case["span"]
        assert found == pytest.approx(case["found"], rel=1e-6)


def test_window_max_is_a_sliding_maximum():
    rng = np.random.default_rng(0)
    for n, w in ((1, 1), (7, 3), (50, 50), (100, 7), (33, 64)):
        x = rng.normal(size=n)
        brute = [x[i:i + w].max() for i in range(n)]
        np.testing.assert_array_equal(A.window_max(x, w), brute)


def test_calibration_tables_are_linear_between_knots_and_flat_past_them():
    knots = [[0.1, 0.0], [0.5, 0.4], [0.9, 1.0]]
    assert A.through(0.0, knots) == 0.0 and A.through(1.0, knots) == 1.0
    assert A.through(0.3, knots) == pytest.approx(0.2)
    assert A.through(0.3, None) == 0.3
    cal = A.Calibration(tables={"estimate": knots})
    assert cal.level("estimate", 0.2) == pytest.approx(0.3)


# --------------------------------------------------------------------------- #
# parsing
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("case", golden("parsing")["numbers"], ids=lambda c: c["text"])
def test_numbers_parse_like_the_reference(case):
    assert parsing.parse_number(case["text"], case["context"], unit=case["unit"]) == case["number"]
    assert parsing.written_unit(case["text"]) == case["written_unit"]


@pytest.mark.parametrize("case", golden("parsing")["dates"], ids=lambda c: c["text"])
def test_dates_parse_like_the_reference(case):
    assert list(parsing.parse_date(case["text"], case["context"])) == case["date"]
