"""The System One request and answer contract (src/server/schemas/modeling/contract_d1.py)."""

import pytest
from pydantic import ValidationError

from src.server.schemas.modeling.config_blocks import validate_block
from src.server.schemas.modeling.contract_d1 import (
    EstimateAnswer,
    OV_SystemOneConfig,
    ReadAnswer,
    ScoreReadout,
    SpokenInstructions,
    SystemOneBatchRequest,
    SystemOneInput,
    SystemOneRequest,
    SystemOneResponse,
    VideoFrames,
)

PNG = "data:image/png;base64,iVBORw0KGgo="


def request(**fields):
    return SystemOneRequest.model_validate({"model": "d1", "state": "s", **fields})


def question(q: dict):
    return request(questions={"q": q}).questions["q"]


@pytest.mark.parametrize("q, kind", [
    ({"type": "noul", "instructions": "Refund?"}, "NoulQuestion"),
    ({"type": "noul", "instructions": "Refund?", "criteria": {"true": "yes", "false": "no"}}, "NoulQuestion"),
    ({"type": "choice", "instructions": "Team?", "criteria": {"a": "A", "b": None}}, "ChoiceQuestion"),
    ({"type": "choice", "instructions": "Topics?", "criteria": {"a": "A"}, "multiple": True}, "ChoiceQuestion"),
    ({"type": "score", "instructions": "Urgent?", "criteria": ["low", "high"]}, "ScoreQuestion"),
    ({"type": "text", "instructions": "Who?"}, "ReadQuestion"),
    ({"type": "date", "instructions": "When?"}, "ReadQuestion"),
    ({"type": "number", "instructions": "How much?", "unit": "EUR"}, "NumberQuestion"),
    ({"type": "number", "instructions": "How many?", "range": [0, 10], "step": 1}, "NumberQuestion"),
    ({"type": "box", "instructions": "Where?"}, "BoxQuestion"),
    ({"type": "boxes", "instructions": "Every cup.", "max": 4}, "BoxesQuestion"),
])
def test_every_model_card_question_type_is_accepted(q, kind):
    assert type(question(q)).__name__ == kind


@pytest.mark.parametrize("q, message", [
    ({"type": "spans", "instructions": "PII"}, "does not match any of the expected tags"),
    ({"type": "noul", "instructions": "   "}, "instructions"),
    ({"type": "choice", "instructions": "x", "criteria": {}}, "at least 1"),
    ({"type": "choice", "instructions": "x", "criteria": ["a", "b"]}, "dictionary"),
    ({"type": "score", "instructions": "x", "criteria": ["only one"]}, "at least 2"),
    ({"type": "score", "instructions": "x", "criteria": [str(i) for i in range(11)]}, "at most 10"),
    ({"type": "number", "instructions": "x", "step": 1}, '"step" needs a "range"'),
    ({"type": "number", "instructions": "x", "range": [5, 1]}, "low to high"),
    ({"type": "number", "instructions": "x", "range": [0, 10], "step": 3}, "divides"),
    ({"type": "noul", "instructions": "x", "multiple": True}, "Extra inputs"),
    ({"type": "box", "instructions": "x", "max": 3}, "Extra inputs"),
    ({"type": "boxes", "instructions": "x", "max": 0}, "greater than or equal to 1"),
    ({"type": "noul", "instructions": "x", "criteria": {"maybe": "?"}}, "Extra inputs"),
])
def test_invalid_questions_are_rejected_with_what_to_change(q, message):
    with pytest.raises(ValidationError, match=message):
        question(q)


def test_number_with_range_is_an_estimate_and_without_a_read():
    assert question({"type": "number", "instructions": "x", "range": [0, 1], "step": 0.25}).estimate
    assert not question({"type": "number", "instructions": "x"}).estimate


def test_spoken_instructions_are_an_input_audio_part():
    q = question({"type": "noul", "instructions": {"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}})
    assert isinstance(q.instructions, SpokenInstructions)
    assert q.instructions.input_audio.format == "wav"


def test_media_are_data_urls_or_content_type_objects():
    r = request(questions={"q": {"type": "noul", "instructions": "x"}},
                images=[PNG, {"content_type": "image/png", "base64": "iVBORw0KGgo="}],
                audio=["data:audio/wav;base64,UklGRg=="], files=["data:video/mp4;base64,AAAA"],
                videos=[{"frames": [PNG, PNG], "fps": 4}, "data:video/mp4;base64,AAAA"])
    assert len(r.images) == 2 and isinstance(r.videos[0], VideoFrames)


@pytest.mark.parametrize("field, value", [
    ("images", ["https://example.com/cat.jpg"]),
    ("audio", ["/etc/passwd"]),
    ("videos", [{"frames": ["file.png"], "fps": 2}]),
    ("videos", [{"frames": [PNG], "fps": 0}]),
])
def test_remote_urls_paths_and_bad_videos_are_refused(field, value):
    with pytest.raises(ValidationError):
        request(questions={"q": {"type": "noul", "instructions": "x"}}, **{field: value})


def test_a_request_needs_questions_and_forbids_unknown_fields():
    with pytest.raises(ValidationError):
        request(questions={})
    with pytest.raises(ValidationError, match="Extra inputs"):
        request(questions={"q": {"type": "noul", "instructions": "x"}}, temperature=0.5)


def test_options_are_unset_on_a_request_unless_given():
    r = request(questions={"q": {"type": "noul", "instructions": "x"}})
    assert r.model_dump(include=set(OV_SystemOneConfig.model_fields), exclude_unset=True) == {}
    r = request(questions={"q": {"type": "noul", "instructions": "x"}}, score_readout="mean", set_size=4)
    assert r.model_dump(include=set(OV_SystemOneConfig.model_fields), exclude_unset=True) == {
        "score_readout": ScoreReadout.MEAN, "set_size": 4}
    for bad in ({"score_readout": "mode"}, {"abstain_below": 0}, {"abstain_below": 1.5}, {"set_size": 0}):
        with pytest.raises(ValidationError):
            request(questions={"q": {"type": "noul", "instructions": "x"}}, **bad)


def test_batch_request_holds_inputs_and_options():
    b = SystemOneBatchRequest.model_validate({"model": "d1", "requests": [
        {"state": "a", "questions": {"q": {"type": "noul", "instructions": "x"}}},
        {"state": None, "images": [PNG], "questions": {"b": {"type": "box", "instructions": "y"}}}],
        "abstain_below": 0.5})
    assert [type(r) for r in b.requests] == [SystemOneInput, SystemOneInput] and b.abstain_below == 0.5
    with pytest.raises(ValidationError):
        SystemOneBatchRequest.model_validate({"model": "d1", "requests": []})


def test_system_one_config_block_validates_against_the_contract():
    assert validate_block("system_one_config", {"score_readout": "argmax", "set_size": 8}, "d1") == {
        "score_readout": ScoreReadout.ARGMAX, "set_size": 8}
    with pytest.raises(ValueError, match="requires model_type 'd1'"):
        validate_block("system_one_config", {"set_size": 8}, "llm")
    with pytest.raises(ValueError, match="unknown key"):
        validate_block("system_one_config", {"temperature": 1.0}, "d1")


def test_answers_keep_their_own_fields_only():
    """Answers validate into their own model and dump with only the fields the engine set."""
    response = SystemOneResponse.model_validate({"model": "d1", "usage": {"input_tokens": 10}, "answers": {
        "total": {"type": "number", "number": 1234, "text": "1 234", "unit": None, "span": [0, 5], "found": 1.0},
        "count": {"type": "number", "number": 2.0, "interval": [2.0, 3.0], "unit": None},
        "payee": {"type": "text", "text": "ACME", "span": [0, 4], "found": 0.9},
        "box": {"type": "box", "box": None, "found": 0.1, "confidence": 0.0},
        "topics": {"type": "choice", "choices": ["a"], "probabilities": {"a": 0.9, "b": 0.1}},
        "team": {"type": "choice", "choice": "a", "confidence": 0.9, "probabilities": {"a": 0.9, "b": 0.1}}}})
    dumped = response.model_dump(exclude_unset=True)
    assert isinstance(response.answers["total"], ReadAnswer) and dumped["answers"]["total"]["number"] == 1234
    assert isinstance(response.answers["count"], EstimateAnswer)
    assert set(dumped["answers"]["payee"]) == {"type", "text", "span", "found"}
    assert dumped["usage"] == {"input_tokens": 10}
