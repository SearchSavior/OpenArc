"""The System One pipeline's orchestration (src/engine/openvino/d1/pipeline.py, d1.py) on fake graphs.

The graphs are stand-ins that record what they are given: the checks are where media features land, which slots are
read, how rows are batched, and which requests fail, not the model's numbers (tests/integration covers those).
"""

import json
import shutil

import numpy as np
import pytest

from d1_support import CHECKPOINT_FILES, materialize, require_checkpoint
from src.engine.openvino.d1 import pipeline as pipeline_module
from src.engine.openvino.d1.d1 import OVD1
from src.engine.openvino.d1.media import MediaError
from src.server.schemas.modeling.contract_d1 import OV_SystemOneConfig, SystemOneBatchRequest, SystemOneInput

HIDDEN = 8


class FakeRequest:
    def __init__(self, part: str, log: list):
        self.part, self.log = part, log

    def infer(self, inputs, share_inputs=False):
        self.log.append((self.part, inputs))
        if self.part == "text_embeddings":
            ids = inputs[0]
            return [np.repeat(ids[..., None].astype(np.float32), HIDDEN, -1)]  # each token's id, everywhere
        if self.part in ("vision_embeddings", "audio_encoder"):
            x = inputs[0]
            tokens = x.shape[1] * x.shape[2] // 4 if self.part == "vision_embeddings" else -(x.shape[2] // -8)
            marker = -1000.0 - len([1 for p, _ in self.log if p == self.part])  # a value no token id has
            return [np.full((x.shape[0], tokens, HIDDEN), marker, np.float32)]
        # language: logits favour each slot's own token id mod 5 among the first tokens; hidden encodes positions
        embeds, slots = inputs["inputs_embeds"], inputs["slot_index"]
        b, t, _ = embeds.shape
        flat = embeds.reshape(b * t, HIDDEN)[:, 0]
        logits = np.zeros((len(slots), 130000), np.float32)
        logits[np.arange(len(slots)), (np.abs(flat[slots]).astype(np.int64) % 5)] = 5.0
        hidden = np.zeros((b, t, HIDDEN), np.float32)
        hidden[:, :, 0] = inputs["position_ids"] / 100  # a token's place in its row, wherever the row is packed
        return {"logits": logits, "last_hidden_state": hidden}


class FakeCompiled:
    def __init__(self, part: str, log: list):
        self.part, self.log = part, log

    def create_infer_request(self):
        return FakeRequest(self.part, self.log)

    def release_memory(self):
        self.log.append(("released", self.part))

    def input(self, name):  # the language graph's PagedAttention cache, as the CPU plugin compiles it
        import openvino as ov

        return FakePort(ov.Type.f32, ov.PartialShape([-1, 2, 32, 16]))


class FakePort:
    def __init__(self, element_type, shape):
        self.element_type, self.shape = element_type, shape

    def get_element_type(self):
        return self.element_type

    def get_partial_shape(self):
        return self.shape


class FakeCore:
    log: list = []

    def compile_model(self, path, device, properties):
        return FakeCompiled(str(path).split("openvino_")[1].removesuffix("_model.xml"), FakeCore.log)

    def get_property(self, device, name):
        return "f32"


def fake_export(name: str, tmp_path) -> str:
    """A checkpoint folder with its real tokenizer and configs and placeholder graph files."""
    folder = require_checkpoint(name)
    out = tmp_path / name
    out.mkdir()
    for f in CHECKPOINT_FILES:
        shutil.copy(folder / f, out / f)
    parts = ["text_embeddings", "language", "vision_embeddings"] + (["audio_encoder"] if "Omni" in name else [])
    for part in parts:
        (out / f"openvino_{part}_model.xml").write_text("<fake/>")
    return str(out)


@pytest.fixture
def pipeline(monkeypatch, tmp_path):
    import openvino

    monkeypatch.setattr(openvino, "Core", FakeCore)
    monkeypatch.setattr(pipeline_module.paged, "read_model", lambda core, path, kv_heads, head_dim: path)
    FakeCore.log = []

    def make(name: str = "d1-2B", **kwargs):
        return pipeline_module.D1Pipeline(fake_export(name, tmp_path), **kwargs)
    return make


TICKET = {"state": "I was charged twice. Refund one.", "questions": {
    "refund": {"type": "noul", "instructions": "Refund?"},
    "team": {"type": "choice", "instructions": "Team?", "criteria": {"billing": None, "shipping": None}},
    "topics": {"type": "choice", "multiple": True, "instructions": "Topics?", "criteria": {"a": None, "b": None}},
    "urgency": {"type": "score", "instructions": "Urgent?", "criteria": ["low", "mid", "high"]},
    "who": {"type": "text", "instructions": "Who?"},
    "count": {"type": "number", "instructions": "How many?", "range": [0, 10], "step": 1}}}
PICTURE = {"state": None, "images": ["@shapes.png"], "questions": {
    "square": {"type": "box", "instructions": "Where is the square?"},
    "circles": {"type": "boxes", "instructions": "Every circle.", "max": 3}}}


def run(pipe, *requests, **options):
    return pipe.system_one([SystemOneInput.model_validate(materialize(r)) for r in requests],
                           OV_SystemOneConfig(**options))


def test_every_question_gets_its_typed_answer(pipeline):
    out = run(pipeline(), TICKET, PICTURE)
    answers = out[0]["answers"]
    assert [a["type"] for a in answers.values()] == ["noul", "choice", "choice", "score", "text", "number"]
    assert set(answers["topics"]) == {"type", "choices", "probabilities"} and "interval" in answers["count"]
    assert out[1]["answers"]["square"]["type"] == "box" and out[1]["answers"]["circles"]["type"] == "boxes"
    assert all(r["usage"]["output_tokens"] == 0 and r["usage"]["input_tokens"] > 0 for r in out)


def test_media_features_fill_exactly_their_placeholders(pipeline):
    pipe = pipeline()
    run(pipe, PICTURE)
    text = next(i for p, i in FakeCore.log if p == "text_embeddings")[0]
    lang = next(i for p, i in FakeCore.log if p == "language")
    image_id = pipe.media_ids["image"]
    at = text == image_id
    embeds = lang["inputs_embeds"][..., 0]
    assert at.sum() == 1200 // 4 * 1  # one picture: 30 x 40 patches, merged 2 x 2
    assert np.all(embeds[at] <= -1000) and np.all(embeds[~at] > -1000)


def test_slot_index_points_at_each_rows_answer_slots(pipeline):
    pipe = pipeline()
    req = pipe.prepare(SystemOneInput.model_validate(TICKET))
    pipe.run([req])
    lang = next(i for p, i in FakeCore.log if p == "language")
    want = [end for row in req.rows for ends in row.ends for end in ends]
    assert list(lang["slot_index"]) == want and all(s < lang["inputs_embeds"].shape[1] for s in want)
    row = req.rows[0]
    assert lang["set_subsequence_begins"][1] == len(row.ids)  # the state view: the whole row, read both ways
    assert lang["set_token_type_ids"][:len(row.ids)].tolist() == [1] * len(row.ids)
    assert lang["window_gather"].tolist() == list(range(len(row.ids)))  # sliding layers: the row, causal
    assert lang["key_cache"].shape[1:] == [2, 32, 16]


def test_rows_are_packed_side_by_side_without_padding(pipeline):
    pipe = pipeline()
    reqs = [pipe.prepare(SystemOneInput.model_validate(materialize(r)))
            for r in (TICKET, {**TICKET, "state": "Another, much longer state " * 20}, PICTURE)]
    pipe.run(reqs)
    lang = next(i for p, i in FakeCore.log if p == "language")
    lengths = [len(row.ids) for req in reqs for row in req.rows]
    assert lang["inputs_embeds"].shape[:2] == (1, sum(lengths))  # one sequence, every token real
    assert lang["row_ids"][0].tolist() == [r for r, n in enumerate(lengths) for _ in range(n)]
    assert lang["position_ids"][0].tolist() == [i for n in lengths for i in range(n)]
    offsets = np.cumsum([0] + lengths)
    want = [offsets[b] + end for b, row in enumerate(row for req in reqs for row in req.rows)
            for ends in row.ends for end in ends]
    assert lang["slot_index"].tolist() == want


def test_pictures_of_one_size_are_encoded_together(pipeline, monkeypatch):
    pipe = pipeline()
    other = {**PICTURE, "images": ["@moving_square_0.png"], "questions": {"n": {"type": "noul", "instructions": "x"}}}
    run(pipe, PICTURE, PICTURE, other)
    calls = [i[0].shape for p, i in FakeCore.log if p == "vision_embeddings"]
    assert sorted(c[0] for c in calls) == [1, 2]  # the two shapes pictures together, the other picture alone
    FakeCore.log.clear()
    monkeypatch.setattr(pipeline_module, "VISION_PATCHES", calls[0][1] * calls[0][2])  # one picture a call
    run(pipe, PICTURE, PICTURE)
    assert [i[0].shape[0] for p, i in FakeCore.log if p == "vision_embeddings"] == [1, 1]


def test_answers_do_not_depend_on_batching(pipeline):
    pipe = pipeline()
    reqs = [TICKET, {**TICKET, "state": "Another, much longer state " * 20}, PICTURE]
    one_pass = run(pipe, *reqs)
    passes = sum(p == "language" for p, _ in FakeCore.log)
    FakeCore.log.clear()
    pipe.token_budget = 64
    many_passes = run(pipe, *reqs)
    assert sum(p == "language" for p, _ in FakeCore.log) > passes == 1
    assert json.dumps(one_pass) == json.dumps(many_passes)
    assert not any(entry[0] == "released" for entry in FakeCore.log)  # small calls keep their buffers


def test_large_calls_hand_back_their_buffers(pipeline, monkeypatch):
    pipe = pipeline()
    monkeypatch.setattr(pipeline_module, "TRIM_TOKENS", 16)
    monkeypatch.setattr(pipeline_module, "RELEASE_TOKENS", 16)
    run(pipe, TICKET)
    released = [entry for entry in FakeCore.log if entry[0] == "released"]
    assert released == [("released", part) for part in ("text_embeddings", "language", "vision_embeddings")]
    assert FakeCore.log[-1][0] == "released"  # once, after the last pass


def test_questions_pack_set_size_to_a_row(pipeline):
    pipe = pipeline()
    many = {"state": "s", "questions": {f"q{i}": {"type": "noul", "instructions": f"q{i}?"} for i in range(37)}}
    assert len(pipe.prepare(SystemOneInput.model_validate(many)).rows) == 3  # 16 a row by default
    assert len(pipe.prepare(SystemOneInput.model_validate(many), OV_SystemOneConfig(set_size=1)).rows) == 37
    out = run(pipe, many, set_size=5)
    assert list(out[0]["answers"]) == [f"q{i}" for i in range(37)]


def test_score_readout_and_abstain_options_apply(pipeline):
    pipe = pipeline()
    q = {"state": "s", "questions": {
        "lvl": {"type": "score", "instructions": "x", "criteria": ["a", "b", "c"]},
        "idk": {"type": "choice", "instructions": "x", "criteria": {"a": None, "b": None, "c": "I don't know"}}}}
    mean = run(pipe, q, score_readout="mean")[0]["answers"]
    assert mean["lvl"]["score"] == pytest.approx(sum(float(k) * p for k, p in mean["lvl"]["probabilities"].items()))
    assert run(pipe, q, abstain_below=1.0)[0]["answers"]["idk"]["choice"] == "c"


@pytest.mark.parametrize("request_, message", [
    ({"state": "s", "questions": {"b": {"type": "box", "instructions": "x"}}}, "exactly one picture"),
    ({"state": None, "images": ["@shapes.png", "@shapes.png"], "questions": {"b": {"type": "box", "instructions": "x"}}},
     "exactly one picture"),
    ({"state": "s", "images": ["@shapes.png"], "questions": {"b": {"type": "boxes", "instructions": "x", "max": 17}}},
     '"max" is at most 16'),
    ({"state": "s", "audio": ["@three_beeps.wav"], "questions": {"q": {"type": "noul", "instructions": "x"}}},
     "takes no audio"),
    ({"state": "s", "questions": {"q": {"type": "noul", "instructions": {
        "type": "input_audio", "input_audio": {"data": "@three_beeps.wav"}}}}}, "takes no audio"),
    ({"state": "s", "images": ["data:image/png;base64,AAAA"], "questions": {"q": {"type": "noul", "instructions": "x"}}},
     "cannot read the picture"),
])
def test_bad_requests_fail_with_what_to_change(pipeline, request_, message):
    with pytest.raises(ValueError, match=message):
        pipeline().prepare(SystemOneInput.model_validate(materialize(request_)))


def test_long_requests_are_refused_before_running(pipeline):
    pipe = pipeline()
    pipe.max_tokens = 20
    with pytest.raises(ValueError, match="past the model's 20"):
        pipe.prepare(SystemOneInput.model_validate(TICKET))


def test_omni_takes_clips_and_spoken_questions(pipeline):
    pipe = pipeline("d1-Omni-2B")
    spoken = {"type": "input_audio", "input_audio": {"data": "@three_beeps.wav", "format": "wav"}}
    out = run(pipe, {"state": "s", "audio": ["@three_beeps.wav"], "images": ["@shapes.png"],
                     "questions": {"q": {"type": "noul", "instructions": spoken}, "w": {"type": "noul", "instructions": "x"}}})
    assert set(out[0]["answers"]) == {"q", "w"}
    assert sum(p == "audio_encoder" for p, _ in FakeCore.log) == 2  # the clip and the spoken question, once each
    assert sum(p == "vision_embeddings" for p, _ in FakeCore.log) == 1


def test_engine_serves_calls_together_and_isolates_a_bad_one(pipeline):
    engine = OVD1.__new__(OVD1)
    engine.pipeline = pipeline()
    good = SystemOneBatchRequest.model_validate({"model": "d1", "requests": [TICKET, TICKET]})
    bad = SystemOneBatchRequest.model_validate({"model": "d1", "requests": [
        TICKET, {"state": "s", "questions": {"b": {"type": "box", "instructions": "x"}}}]})
    results = engine.serve([good, bad, good])
    assert isinstance(results[1], ValueError) and "picture" in str(results[1])
    assert [len(r["responses"]) for r in (results[0], results[2])] == [2, 2]
    assert results[0]["metrics"]["calls_batched"] == 2
    assert sum(p == "language" for p, _ in FakeCore.log) == 1  # four requests, one pass
    assert results[0]["responses"] == results[2]["responses"]
    assert isinstance(MediaError("x"), ValueError)
