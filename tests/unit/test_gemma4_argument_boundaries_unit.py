import json
from types import SimpleNamespace

import numpy as np
import pytest

from src.engine.ov_genai.tool_parse import gemma4


QUOTE = '<|"|>'
QUOTE_ID = 52
CASES = [
    (f"text:{QUOTE}  keep spaces, too  {QUOTE}", {"text": "  keep spaces, too  "}),
    ("values:[[1,2], {items:[3,4]}], next:ok", {"values": "[[1,2], {items:[3,4]}]", "next": "ok"}),
    ("numbers:[1.5, 3.0]", {"numbers": "[1.5, 3.0]"}),
    (
        f"text:{QUOTE}Hello, world, this has commas.{QUOTE}",
        {"text": "Hello, world, this has commas."},
    ),
    (
        f"text:{QUOTE}braces }}{{, brackets ][ and a colon: 日本語{QUOTE}, next:ok",
        {"text": "braces }{, brackets ][ and a colon: 日本語", "next": "ok"},
    ),
    (
        'opts:{items:[1, {note:"comma, brace } and escaped \\\"quote\\\""}]}, next:ok',
        {"opts": '{items:[1, {note:"comma, brace } and escaped \\\"quote\\\""}]}', "next": "ok"},
    ),
    (f"text:{QUOTE}{QUOTE}, numbers:[]", {"text": "", "numbers": "[]"}),
    (
        f"opts:{{note:{QUOTE}a, b }} c{QUOTE}, items:[1,2]}}",
        {"opts": '{note:"a, b } c", items:[1,2]}'},
    ),
]


def _events(payload):
    parts = payload.split(QUOTE)
    for index, part in enumerate(parts):
        if index:
            yield "", [QUOTE_ID]
        if part:
            yield part, []


@pytest.mark.parametrize("arguments, expected", CASES)
def test_gemma_raw_argument_boundaries(arguments, expected):
    _, content, calls = gemma4.parse_generation(
        f"<|tool_call>call:example{{{arguments}}}<tool_call|>"
    )
    assert content == ""
    assert json.loads(calls[0]["function"]["arguments"]) == expected


@pytest.mark.parametrize("arguments, expected", CASES)
@pytest.mark.parametrize("chunk_size", [1, 3, 1000])
def test_gemma_streamed_argument_boundaries(arguments, expected, chunk_size):
    fragments = []
    parser = gemma4.Gemma4ToolCallParser(on_fragment=fragments.append)
    parser.parse({}, "", [gemma4.TOOL_OPEN_ID])
    for text, ids in _events(f"call:example{{{arguments}}}"):
        if ids:
            parser.parse({}, "", ids)
        for offset in range(0, len(text), chunk_size):
            parser.parse({}, text[offset:offset + chunk_size], [])
    parser.parse({}, "", [gemma4.TOOL_CLOSE_ID])
    parser.finalize()
    assert parser.errors == []
    assert json.loads(parser.completed_calls[0]["function"]["arguments"]) == expected
    streamed = "".join(f["function"].get("arguments", "") for f in fragments)
    assert json.loads(streamed) == expected


class _QuoteDroppingTokenizer:
    """Like the engine tokenizer, default decode hides special quote tokens."""

    tags = {
        gemma4.TOOL_OPEN: gemma4.TOOL_OPEN_ID,
        gemma4.TOOL_CLOSE: gemma4.TOOL_CLOSE_ID,
        gemma4.CHANNEL_OPEN: gemma4.CHANNEL_OPEN_ID,
        gemma4.CHANNEL_CLOSE: gemma4.CHANNEL_CLOSE_ID,
        QUOTE: QUOTE_ID,
    }

    def encode(self, text):
        return SimpleNamespace(input_ids=SimpleNamespace(data=np.array([[self.tags[text]]])))

    def decode(self, ids):
        return "".join(chr(i - 1000) for i in ids if i >= 1000)


@pytest.mark.parametrize("batched", [False, True])
def test_gemma_streamer_preserves_special_quotes_and_raw_text(batched):
    raw = (
        f"<|tool_call>call:echo{{text:{QUOTE}Hello, world }} [!{QUOTE}}}<tool_call|>"
        "<|tool_call>call:add{numbers:[1.5, 3.0]}<tool_call|>"
    )
    tokens = []
    for text, ids in _events("call:echo{" + f"text:{QUOTE}Hello, world }} [!{QUOTE}" + "}"):
        tokens.extend(ids or [ord(ch) + 1000 for ch in text])
    tokens = [gemma4.TOOL_OPEN_ID, *tokens, gemma4.TOOL_CLOSE_ID]
    tokens += [gemma4.TOOL_OPEN_ID]
    tokens += [ord(ch) + 1000 for ch in "call:add{numbers:[1.5, 3.0]}"]
    tokens += [gemma4.TOOL_CLOSE_ID]
    streamer = gemma4.Gemma4ToolCallStreamer(_QuoteDroppingTokenizer(), SimpleNamespace())
    for chunk in ([tokens] if batched else tokens):
        streamer.write(chunk)
    streamer.end()
    assert streamer.raw_text == raw
    expected = [{"text": "Hello, world } [!"}, {"numbers": "[1.5, 3.0]"}]
    assert streamer.tool_parser.errors == []
    assert [json.loads(c["function"]["arguments"]) for c in streamer.tool_parser.completed_calls] == expected
    assert [json.loads(c["function"]["arguments"]) for c in gemma4.parse_generation(raw)[2]] == expected


def test_gemma_quoted_state_resets_between_values_and_calls():
    parser = gemma4.Gemma4ToolCallParser()
    for _ in range(2):
        parser.parse({}, "", [gemma4.TOOL_OPEN_ID])
        for text, ids in _events(f"call:echo{{text:{QUOTE}a, }} b{QUOTE}, next:ok}}"):
            parser.parse({}, text, ids)
        parser.parse({}, "", [gemma4.TOOL_CLOSE_ID])
    assert parser.errors == []
    assert len(parser.completed_calls) == 2
    parser.reset()
    parser.parse({}, "", [gemma4.TOOL_OPEN_ID])
    parser.parse({}, "call:empty{}", [])
    parser.parse({}, "", [gemma4.TOOL_CLOSE_ID])
    assert parser.completed_calls[0]["function"]["arguments"] == "{}"


def test_gemma_quote_tokens_stay_in_their_thought_channel():
    raw = (
        gemma4.CHANNEL_OPEN + f'thought\nA {QUOTE}quoted, thought{QUOTE}.\n'
        + gemma4.CHANNEL_CLOSE + f'An {QUOTE}answer{QUOTE}.'
    )
    tokens = [gemma4.CHANNEL_OPEN_ID]
    for text, ids in _events(f'thought\nA {QUOTE}quoted, thought{QUOTE}.\n'):
        tokens.extend(ids or [ord(ch) + 1000 for ch in text])
    tokens.append(gemma4.CHANNEL_CLOSE_ID)
    for text, ids in _events(f'An {QUOTE}answer{QUOTE}.'):
        tokens.extend(ids or [ord(ch) + 1000 for ch in text])
    streamer = gemma4.Gemma4ToolCallStreamer(_QuoteDroppingTokenizer(), SimpleNamespace())
    streamer.write(tokens)
    streamer.end()
    deltas = []
    while not streamer.text_queue.empty():
        item = streamer.text_queue.get_nowait()
        if item is not None:
            deltas.extend(item["chat_delta"])
    assert "".join(d.get("reasoning_content", "") for d in deltas) == 'A "quoted, thought".'
    assert "".join(d.get("content", "") for d in deltas) == 'An "answer".'
    assert gemma4.parse_generation(raw) == ('A "quoted, thought".', 'An "answer".', None)


def test_gemma_raw_content_quote_tokens():
    assert gemma4.parse_generation(f'An {QUOTE}answer{QUOTE}.') == ('', 'An "answer".', None)
