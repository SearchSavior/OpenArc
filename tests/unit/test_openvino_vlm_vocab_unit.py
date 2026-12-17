"""Per-architecture token-id enums (``text/vocab.py``) and the id-only rule they enforce.

* every released checkpoint's (``vlm_hub.RELEASED``) and tiny export's ``tokenizer.json`` / ``config.json`` agree
  with its enum, and a disagreeing one is refused;
* the output parser cuts buckets on ids before decoding: no boundary id is ever handed to the tokenizer's decoder;
* ``TextStream`` drops the framing newline ids at bucket edges by id;
* the turn-ending ids a format declares are ones the vendor's own ``generation_config.json`` stops on.

Everything but the tiny-export check runs on the released files: they are the format the parsers follow.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from test_openvino_vlm_hub_postprocess_unit import ASSISTANT, TOOLS, _turn  # noqa: E402
from vlm_hub import RELEASED, TINY_MODELS, preprocessor, released_dir, released_preprocessor  # noqa: E402

from src.engine.openvino.vlm.postprocess.parser import OutputFormat  # noqa: E402
from src.engine.openvino.vlm.postprocess.text_stream import TextStream  # noqa: E402
from src.engine.openvino.vlm.text.vocab import (  # noqa: E402
    VOCABS,
    Gemma4Vocab,
    MiniCPMV26Vocab,
    MiniCPMV45Vocab,
    MiniCPMV46Vocab,
    Qwen3VLVocab,
    Qwen35Vocab,
    VocabularyError,
    load_vocab,
    vocab_for,
)

MODELS = list(RELEASED)
SOURCES = [("released", m) for m in RELEASED] + [("tiny", m) for m in TINY_MODELS]
EXPECTED = {
    "qwen3_vl": "Qwen3VLVocab",
    **dict.fromkeys(("qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_exp", "qwen4_moe"), "Qwen35Vocab"),
    **dict.fromkeys(("gemma4", "gemma4_unified"), "Gemma4Vocab"),
    "muse_glimmer": "MuseGlimmerVocab",
    **dict.fromkeys(("minicpmv4_6", "minicpmv4_6_thinking", "minicpmv4_7", "minicpm_ocr"), "MiniCPMV46Vocab"),
    "minicpmv": "MiniCPMV26Vocab",
    "minicpmv4_5": "MiniCPMV45Vocab",
    "minicpmo": "MiniCPMO26Vocab",
    "lfm3_vl": "LFM3Vocab",
    "lfm3_omni": "LFM3OmniVocab",
}


# ================================================================================================ load-time check
def test_every_checkpoint_has_an_expected_vocab():
    assert set(EXPECTED) == set(RELEASED) | set(TINY_MODELS)


@pytest.mark.parametrize("source,model", SOURCES, ids=[f"{s}-{m}" for s, m in SOURCES])
def test_checkpoint_matches_its_vocab(source, model):
    pre = released_preprocessor(model) if source == "released" else preprocessor(model)
    assert pre.vocab.__name__ == EXPECTED[model]
    assert load_vocab(pre.tokenizer, pre.config) is pre.vocab
    for member in pre.vocab:
        assert pre.tokenizer.decode([int(member)], skip_special_tokens=False) == member.text


def test_another_vocabulary_is_refused():
    """Qwen3-VL's tokenizer is not the 248k Qwen3.5 vocabulary: loading it as such would mis-slice silently."""
    pre = released_preprocessor("qwen3_vl")
    with pytest.raises(VocabularyError, match="Qwen35Vocab"):
        Qwen35Vocab.verify(pre.tokenizer, pre.config)


def test_config_media_ids_must_agree():
    pre = released_preprocessor("qwen3_vl")
    config = {**pre.config, "image_token_id": int(Qwen3VLVocab.VIDEO_PAD)}
    with pytest.raises(VocabularyError, match="image_token_id"):
        Qwen3VLVocab.verify(pre.tokenizer, config)
    nested = {**pre.config, "text_config": {**(pre.config.get("text_config") or {}), "vision_start_token_id": 1}}
    with pytest.raises(VocabularyError, match="vision_start_token_id"):
        Qwen3VLVocab.verify(pre.tokenizer, {k: v for k, v in nested.items() if k != "vision_start_token_id"})


def test_vocab_for_picks_by_model_type_and_minicpm_version():
    assert vocab_for({"model_type": "qwen4_moe"}) is Qwen35Vocab
    assert vocab_for({"model_type": "gemma4_unified"}) is Gemma4Vocab
    assert vocab_for({"model_type": "minicpmv"}) is MiniCPMV26Vocab
    assert vocab_for({"model_type": "minicpmv", "version": 4.5}) is MiniCPMV45Vocab
    assert vocab_for({"model_type": "minicpmv4_7"}) is MiniCPMV46Vocab
    with pytest.raises(VocabularyError, match="4.0"):
        vocab_for({"model_type": "minicpmv", "version": 4.0})
    with pytest.raises(VocabularyError, match="llava"):
        vocab_for({"model_type": "llava"})


@pytest.mark.parametrize("vocab", sorted(set(VOCABS.values()) | {MiniCPMV26Vocab, MiniCPMV45Vocab}, key=lambda v: v.__name__))
def test_vocab_ids_and_names_are_unique(vocab):
    assert len({int(m) for m in vocab}) == len(vocab.__members__), "an alias would hide a member"
    assert vocab.of(-1) is None and vocab.get("NOT_A_MEMBER") is None


def test_member_with_id_zero_is_found():
    """Gemma's PAD is id 0: lookups must test ``is None``, not truthiness."""
    assert Gemma4Vocab.of(0) is Gemma4Vocab.PAD
    assert Gemma4Vocab.ids(("PAD", "MISSING", "EOS")) == [0, 1]


def test_output_format_refuses_a_vocab_without_its_parser_tokens():
    pre = released_preprocessor("qwen3_vl")
    with pytest.raises(VocabularyError, match="CHANNEL_OPEN"):
        OutputFormat(pre.tokenizer, Qwen3VLVocab, "gemma4")


# ================================================================================================ ids before text
class DecodeSpy:
    """The checkpoint's tokenizer, recording every id list the parser decodes."""

    def __init__(self, tokenizer):
        self._tokenizer = tokenizer
        self.decoded: List[List[int]] = []

    def decode(self, ids, skip_special_tokens=True):
        ids = [int(ids)] if isinstance(ids, int) else [int(i) for i in ids]
        self.decoded.append(ids)
        return self._tokenizer.decode(ids, skip_special_tokens=skip_special_tokens)

    def __getattr__(self, name):
        return getattr(self._tokenizer, name)


@pytest.mark.parametrize("model", [m for m in MODELS if m != "minicpmv"])  # MiniCPM-V 2.6 has no boundaries
def test_boundary_ids_are_never_decoded(model):
    """Buckets are cut on vocab ids first; the decoder only ever sees the ids inside a bucket."""
    pre = released_preprocessor(model)
    boundaries = {int(m) for m in pre.vocab if m.text in pre.tokenizer.added_tokens and not m.text.isspace()}
    prompt, generated, stopped = _turn(model, ASSISTANT)
    assert set(generated) & boundaries, "the template wrote no boundary"
    spy = DecodeSpy(pre.tokenizer)
    parser = OutputFormat(spy, pre.vocab, pre.config["model_type"]).parser(TOOLS if "tools" in pre.template.variables else None, prompt)
    for token in generated:
        parser.feed([token])
    parser.finish(stopped=stopped)
    assert spy.decoded, "nothing was decoded"
    leaked = {pre.vocab.of(i).name for ids in spy.decoded for i in ids if i in boundaries}
    assert not leaked


# ================================================================================================ framing
@pytest.mark.parametrize("model", ["qwen3_vl", "gemma4"])
def test_text_stream_drops_framing_ids_at_the_edges_only(model):
    pre = released_preprocessor(model)
    tok, vocab = pre.tokenizer, pre.vocab
    framing = frozenset(vocab.ids(("NEWLINE", "DOUBLE_NEWLINE")))
    newline, double = int(vocab.NEWLINE), int(vocab.DOUBLE_NEWLINE)
    hi, there = tok.encode_plain("Hi"), tok.encode_plain(" there")

    stream = TextStream(tok, framing)
    out = "".join(stream.push(i) for i in [newline, double, *hi, newline, *there, double, newline]) + stream.close()
    assert out == tok.decode(hi + [newline] + there)

    stream = TextStream(tok, framing)
    out = "".join(stream.push(i) for i in [newline, double]) + stream.close()
    assert out == ""

    stream = TextStream(tok, frozenset())
    out = "".join(stream.push(i) for i in [newline, *hi]) + stream.close()
    assert out == tok.decode([newline] + hi)


# ================================================================================================ turn stops
@pytest.mark.parametrize("model", MODELS)
def test_format_stops_are_the_vendors(model):
    """The turn-ending ids a format declares are stop ids of the released ``generation_config.json`` (when the
    release ships one: Qwen3.5-0.8B and MiniCPM-o 2.6 do not, and stop on the format's ids alone)."""
    pre = released_preprocessor(model)
    stops = OutputFormat(pre.tokenizer, pre.vocab, pre.config["model_type"]).stop_token_ids
    assert stops == set(pre.vocab.ids(("TURN_END",) + (("TOOL_RESPONSE_OPEN",) if model.startswith("gemma4") else ())))
    path = released_dir(model) / "generation_config.json"
    if path.exists():
        eos = json.loads(path.read_text())["eos_token_id"]
        assert stops <= set(eos if isinstance(eos, list) else [eos])


@pytest.mark.parametrize("model", ["gemma4", "gemma4_unified", "muse_glimmer"])
def test_tool_call_turns_end_on_a_format_stop(model):
    """Gemma 4 hands the turn to the tool with ``<|tool_response>``, Muse Glimmer ends it with ``<|eot|>``: the
    parser never sees either (they are stops), and the call before it is read."""
    prompt, generated, stopped = _turn(model, ASSISTANT)
    assert stopped
    pre = released_preprocessor(model)
    parser = OutputFormat(pre.tokenizer, pre.vocab, pre.config["model_type"]).parser(TOOLS, prompt)
    parser.feed(generated)
    parser.finish(stopped=True)
    message = parser.message()
    assert [c["function"]["name"] for c in message["tool_calls"]] == ["get_weather"]
    assert "<|" not in (message["content"] or "") + message.get("reasoning_content", "")
