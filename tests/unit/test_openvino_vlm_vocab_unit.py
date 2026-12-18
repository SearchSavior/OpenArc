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
from vlm_hub import RELEASED, TINY_MODELS, desc, desc_name, output_format, preprocessor, released_dir, released_preprocessor  # noqa: E402

from src.engine.openvino.model_desc import ArcModelDesc, UnsupportedModelError  # noqa: E402
from src.engine.openvino.postprocess.parser import Gemma4Parser, OutputFormat  # noqa: E402
from src.engine.openvino.postprocess.text_stream import TextStream  # noqa: E402
from src.engine.openvino.text.vocab import Gemma4Vocab, Qwen3VLVocab, Qwen35Vocab, VocabularyError  # noqa: E402

MODELS = list(RELEASED)
SOURCES = [("released", m) for m in RELEASED] + [("tiny", m) for m in TINY_MODELS]
QWEN3_VL = "Qwen3VLForConditionalGeneration"
GEMMA4 = "Gemma4ForConditionalGeneration"
EXPECTED = {
    "Qwen3VLForConditionalGeneration": "Qwen3VLVocab",
    "Qwen3_5ForConditionalGeneration": "Qwen35Vocab",
    "Qwen3_5MoeForConditionalGeneration": "Qwen35Vocab",
    "Qwen4ForConditionalGeneration": "Qwen35Vocab",
    "Qwen4ExpForConditionalGeneration": "Qwen35Vocab",
    "Qwen4MoeForConditionalGeneration": "Qwen35Vocab",
    "Gemma4ForConditionalGeneration": "Gemma4Vocab",
    "Gemma4UnifiedForConditionalGeneration": "Gemma4Vocab",
    "MuseGlimmerForConditionalGeneration": "MuseGlimmerVocab",
    "MiniCPMV4_7ForConditionalGeneration": "MiniCPMV47Vocab",
    "Lfm3VlForConditionalGeneration": "LFM3Vocab",
    "Lfm3OmniForConditionalGeneration": "LFM3OmniVocab",
}


# ================================================================================================ load-time check
def test_every_model_has_an_expected_vocab():
    assert set(EXPECTED) == {m.name for m in ArcModelDesc}
    assert {desc(m).name for m in RELEASED} | {desc(m).name for m in TINY_MODELS} <= set(EXPECTED)


@pytest.mark.parametrize("source,model", SOURCES, ids=[f"{s}-{m}" for s, m in SOURCES])
def test_checkpoint_matches_its_vocab(source, model):
    pre = released_preprocessor(model) if source == "released" else preprocessor(model)
    assert pre.vocab.__name__ == EXPECTED[desc(model).name]
    assert pre.vocab is desc(model).vocab
    pre.vocab.verify(pre.tokenizer, pre.config)
    for member in pre.vocab:
        assert pre.tokenizer.decode([int(member)], skip_special_tokens=False) == member.text


def test_another_vocabulary_is_refused():
    """Qwen3-VL's tokenizer is not the 248k Qwen3.5 vocabulary: loading it as such would mis-slice silently."""
    pre = released_preprocessor(QWEN3_VL)
    with pytest.raises(VocabularyError, match="Qwen35Vocab"):
        Qwen35Vocab.verify(pre.tokenizer, pre.config)


def test_config_media_ids_must_agree():
    pre = released_preprocessor(QWEN3_VL)
    config = {**pre.config, "image_token_id": int(Qwen3VLVocab.VIDEO_PAD)}
    with pytest.raises(VocabularyError, match="image_token_id"):
        Qwen3VLVocab.verify(pre.tokenizer, config)
    nested = {**pre.config, "text_config": {**(pre.config.get("text_config") or {}), "vision_start_token_id": 1}}
    with pytest.raises(VocabularyError, match="vision_start_token_id"):
        Qwen3VLVocab.verify(pre.tokenizer, {k: v for k, v in nested.items() if k != "vision_start_token_id"})


def test_a_checkpoint_registered_as_another_model_is_refused():
    """The registered model must be the one ``config.json`` names (model_type and architectures)."""
    with pytest.raises(UnsupportedModelError, match="model_type is 'qwen3_5', not 'qwen3_vl'"):
        ArcModelDesc.Qwen3VLForConditionalGeneration.preprocessor(released_dir("Qwen3_5ForConditionalGeneration"))


def test_a_checkpoint_whose_token_ids_differ_is_refused(tmp_path):
    """A config.json that names the model is not enough: the tokenizer must carry its token ids."""
    import shutil

    qwen3_5 = released_dir("Qwen3_5ForConditionalGeneration")
    for path in qwen3_5.iterdir():
        shutil.copy(path, tmp_path / path.name)
    vl = json.loads((released_dir(QWEN3_VL) / "config.json").read_text())
    (tmp_path / "config.json").write_text(json.dumps({**json.loads((qwen3_5 / "config.json").read_text()), "model_type": vl["model_type"], "architectures": vl["architectures"]}))
    with pytest.raises(VocabularyError, match="Qwen3VLVocab"):
        ArcModelDesc.Qwen3VLForConditionalGeneration.preprocessor(tmp_path)


@pytest.mark.parametrize("vocab", sorted({m.vocab for m in ArcModelDesc}, key=lambda v: v.__name__))
def test_vocab_ids_and_names_are_unique(vocab):
    assert len({int(m) for m in vocab}) == len(vocab.__members__), "an alias would hide a member"
    assert vocab.of(-1) is None and vocab.get("NOT_A_MEMBER") is None


def test_member_with_id_zero_is_found():
    """Gemma's PAD is id 0: lookups must test ``is None``, not truthiness."""
    assert Gemma4Vocab.of(0) is Gemma4Vocab.PAD
    assert Gemma4Vocab.ids(("PAD", "MISSING", "EOS")) == [0, 1]


def test_output_format_refuses_a_vocab_without_its_parser_tokens():
    pre = released_preprocessor(QWEN3_VL)
    with pytest.raises(VocabularyError, match="CHANNEL_OPEN"):
        OutputFormat(pre.tokenizer, Qwen3VLVocab, Gemma4Parser)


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


@pytest.mark.parametrize("model", MODELS)
def test_boundary_ids_are_never_decoded(model):
    """Buckets are cut on vocab ids first; the decoder only ever sees the ids inside a bucket."""
    pre = released_preprocessor(model)
    boundaries = {int(m) for m in pre.vocab if m.text in pre.tokenizer.added_tokens and not m.text.isspace()}
    prompt, generated, stopped = _turn(model, ASSISTANT)
    assert set(generated) & boundaries, "the template wrote no boundary"
    spy = DecodeSpy(pre.tokenizer)
    model_desc = desc(model)
    parser = OutputFormat(spy, model_desc.vocab, model_desc.parser).parser(TOOLS if "tools" in pre.template.variables else None, prompt)
    for token in generated:
        parser.feed([token])
    parser.finish(stopped=stopped)
    assert spy.decoded, "nothing was decoded"
    leaked = {pre.vocab.of(i).name for ids in spy.decoded for i in ids if i in boundaries}
    assert not leaked


# ================================================================================================ framing
@pytest.mark.parametrize("model", [QWEN3_VL, GEMMA4])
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
    stops = output_format(pre).stop_token_ids
    assert stops == set(pre.vocab.ids(("TURN_END",) + (("TOOL_RESPONSE_OPEN",) if desc(model).parser is Gemma4Parser else ())))
    path = released_dir(model) / "generation_config.json"
    if path.exists():
        eos = json.loads(path.read_text())["eos_token_id"]
        assert stops <= set(eos if isinstance(eos, list) else [eos])


@pytest.mark.parametrize("model", [m for m in MODELS if desc_name(m).startswith(("Gemma4", "MuseGlimmer"))])
def test_tool_call_turns_end_on_a_format_stop(model):
    """Gemma 4 hands the turn to the tool with ``<|tool_response>``, Muse Glimmer ends it with ``<|eot|>``: the
    parser never sees either (they are stops), and the call before it is read."""
    prompt, generated, stopped = _turn(model, ASSISTANT)
    assert stopped
    pre = released_preprocessor(model)
    parser = output_format(pre).parser(TOOLS, prompt)
    parser.feed(generated)
    parser.finish(stopped=True)
    message = parser.message()
    assert [c["function"]["name"] for c in message["tool_calls"]] == ["get_weather"]
    assert "<|" not in (message["content"] or "") + message.get("reasoning_content", "")
