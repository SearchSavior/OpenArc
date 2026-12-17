"""Qwen4 against the vendor's own reference implementation.

Qwen4 ships its chat protocol as Python (``encoding_qwen4.py``, pinned with the checkpoint in ``vlm_hub.RELEASED``):
``Qwen4ChatEncoder`` turns messages into token ids, tokenizing scaffolding with special tokens on and every data
segment with them off; ``parse_assistant_response_ids`` cuts a generated turn on control-token ids and decodes the
spans between them. Both are the design OpenArc's preprocessing and output parser follow, so here they are the
reference: the prompt ids must be identical, and the parsed message must be the same.

The reference module is plain Python (no tokenizer of its own): it gets our tokenizer through its
``tokenize_segment(text, allow_special)`` protocol (``encode`` / ``encode_plain``).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vlm_hub import RELEASED, released_preprocessor, snapshot  # noqa: E402

from src.engine.openvino.vlm.postprocess.parser import OutputFormat  # noqa: E402

MODEL = "qwen4_moe"
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather of a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
                "required": ["city"],
            },
        },
    }
]
SPELLED = "<think> </think> <tool_call> </tool_call> <|im_start|> <|im_end|> <|image_pad|> <|vision_start|>"


@lru_cache(maxsize=None)
def reference() -> ModuleType:
    model = RELEASED[MODEL]
    path = snapshot(model.repo_id, model.revision, ["encoding_qwen4.py"]) / "encoding_qwen4.py"
    name = "_openarc_qwen4_reference"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module  # dataclasses look their module up while the class is built
    spec.loader.exec_module(module)
    return module


class Segments:
    """Our tokenizer through the reference's ``TokenizerProtocol``."""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> List[int]:
        return self.tokenizer.encode(text) if allow_special else self.tokenizer.encode_plain(text)

    def decode(self, token_ids, **kwargs) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        return self.tokenizer.decode(ids, skip_special_tokens=False)


def _encoder():
    return reference().Qwen4ChatEncoder(Segments(released_preprocessor(MODEL).tokenizer))


def _ours(messages, tools, **kwargs) -> List[int]:
    pre = released_preprocessor(MODEL)
    return list(pre.template.encode(pre.render(messages, tools=tools, add_generation_prompt=True, **kwargs).text))


# ================================================================================================ prompts
PROMPTS: Dict[str, Any] = {
    "user": ([{"role": "user", "content": "What is the weather in Paris?"}], None, {}),
    "tools": ([{"role": "user", "content": "weather?"}], TOOLS, {}),
    "system-and-tools": ([{"role": "system", "content": "Be brief."}, {"role": "user", "content": "hi"}], TOOLS, {}),
    "spelled-in-user": ([{"role": "user", "content": f"Write a merge function. {SPELLED} done"}], None, {}),
    "spelled-at-edges": ([{"role": "user", "content": "<think>middle</tool_call>"}], None, {}),
    "history": (
        [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "Hello.", "reasoning_content": "Greet back."},
            {"role": "user", "content": "again"},
        ],
        None,
        {},
    ),
    "history-spelled": (
        [
            {"role": "user", "content": f"q {SPELLED}"},
            {"role": "assistant", "content": f"a {SPELLED}", "reasoning_content": f"r {SPELLED}"},
            {"role": "user", "content": "next"},
        ],
        None,
        {},
    ),
    "tool-round-trip": (
        [
            {"role": "user", "content": "weather?"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 2}}}],
            },
            {"role": "tool", "content": '{"sky": "clear"}'},
        ],
        TOOLS,
        {},
    ),
    "effort-low": ([{"role": "user", "content": "hi"}], None, {"reasoning_effort": "low"}),
    "thinking-off": ([{"role": "user", "content": "hi"}], None, {"enable_thinking": False}),
}


@pytest.mark.parametrize("case", list(PROMPTS))
def test_prompt_ids_match_the_reference_encoder(case):
    messages, tools, kwargs = PROMPTS[case]
    expected = _encoder().render_tokens(messages, tools, add_generation_prompt=True, **kwargs)
    assert _ours(messages, tools, **kwargs) == expected


# ================================================================================================ parsing
TURNS: Dict[str, Dict[str, Any]] = {
    "reasoning-content-call": {
        "role": "assistant",
        "reasoning_content": "Let me think <tool_call> about it.",
        "content": "Checking the <think> weather.",
        "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": 'Paris "x"', "days": 3}}}],
    },
    "content-only": {"role": "assistant", "content": "Sunny, 21 degrees.\n\nEnjoy."},
    "reasoning-only-call": {
        "role": "assistant",
        "reasoning_content": "Need data.",
        "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Oslo"}}}],
    },
    "two-calls": {
        "role": "assistant",
        "content": "Both:",
        "tool_calls": [
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Paris", "days": 1}}},
            {"type": "function", "function": {"name": "get_weather", "arguments": {"city": "Rome", "days": 2}}},
        ],
    },
    "multiline-argument": {
        "role": "assistant",
        "tool_calls": [{"type": "function", "function": {"name": "get_weather", "arguments": {"city": "New\nYork"}}}],
    },
}
USER = [{"role": "user", "content": "weather?"}]


def _generated(turn: Dict[str, Any]):
    """(prompt ids, generated ids up to the stop) of ``turn`` as the reference encoder writes it."""
    encoder = _encoder()
    prompt = encoder.render_tokens(USER, TOOLS, add_generation_prompt=True)
    full = encoder.render_tokens(USER + [turn], TOOLS)
    assert full[: len(prompt)] == prompt, "the generation prompt is not a prefix of the rendered turn"
    pre = released_preprocessor(MODEL)
    stops = OutputFormat(pre.tokenizer, pre.vocab, pre.config["model_type"]).stop_token_ids
    generated = full[len(prompt) :]
    cut = next(i for i, t in enumerate(generated) if t in stops)
    return prompt, generated[:cut]


@pytest.mark.parametrize("case", list(TURNS))
def test_parsed_message_matches_the_reference_parser(case):
    prompt, generated = _generated(TURNS[case])
    pre = released_preprocessor(MODEL)
    think_open = int(pre.vocab.THINK_OPEN)
    assert prompt[-1] == think_open, "Qwen4's generation prompt pre-fills <think>"
    expected = reference().parse_assistant_response_ids([think_open] + generated, Segments(pre.tokenizer))

    for step in (1, len(generated)):
        parser = OutputFormat(pre.tokenizer, pre.vocab, pre.config["model_type"]).parser(TOOLS, prompt)
        for start in range(0, len(generated), step):
            parser.feed(generated[start : start + step])
        parser.finish(stopped=True)
        message = parser.message()
        assert (message.get("reasoning_content") or None) == (expected["reasoning_content"] or None)
        assert message["content"] == expected["content"]
        calls = [(c["function"]["name"], json.loads(c["function"]["arguments"])) for c in message.get("tool_calls", [])]
        assert calls == [(c["name"], c["arguments"]) for c in expected["tool_calls"]]
