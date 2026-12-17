"""Generated token ids -> OpenAI chat buckets: ``reasoning_content``, ``content`` and ``tool_calls``.

Postprocessing happens on token ids, before any detokenization. Each architecture's ``Vocab`` enum
(``text.vocab``) lists the ids that open and close its reasoning, tool calls, channels or message headers; the
parser looks every generated id up in that enum and switches buckets on those ids alone. Detokenized text is never
inspected: a model writing ``<think>`` or ``<tool_call>`` as ordinary text (other ids) cannot open a bucket, and the
template's framing newlines are dropped by id (``text_stream``).

Only once a bucket's ids are known are they decoded: reasoning and content stream out as text, and a tool-call
slice (cut by its open / close ids) is decoded whole and read by the format's payload parser (``tool_calls``) into
the OpenAI ``name`` / ``arguments``.

``feed`` takes ids as they are generated and returns OpenAI streaming deltas (``{"reasoning_content": ...}``,
``{"content": ...}``, ``{"tool_calls": [...]}``); ``finish`` flushes. ``message`` is the complete assistant message.
Tool calls are emitted whole, as one delta each, once their closing id arrives.
"""

from __future__ import annotations

import logging
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple, Type

from src.engine.openvino.vlm.postprocess.text_stream import TextStream
from src.engine.openvino.vlm.postprocess.tool_calls import (
    Call,
    ToolCallError,
    ToolSchemas,
    openai_tool_call,
    parse_atem_xml,
    parse_gemma4,
    parse_hermes,
    parse_qwen_xml,
)
from src.engine.openvino.vlm.text.tokenizer import Tokenizer
from src.engine.openvino.vlm.text.vocab import Vocab, VocabularyError

logger = logging.getLogger(__name__)

REASONING = "reasoning_content"
CONTENT = "content"
FRAMING = ("NEWLINE", "DOUBLE_NEWLINE")


class OutputParser:
    """Base: bucket bookkeeping, streaming text and tool-call emission. Formats implement ``start`` (the bucket the
    prompt leaves open) and ``on_token`` (return ``True`` when a ``vocab`` member was consumed as a boundary)."""

    #: ``vocab`` members the format cannot work without.
    required: ClassVar[Tuple[str, ...]] = ()
    #: Capture kinds a stop token ends (the stop token itself never reaches the parser).
    closed_by_stop: ClassVar[Tuple[str, ...]] = ()
    #: ``vocab`` members that end the model's turn. The engine stops on them as well as on the ids of
    #: ``generation_config.json``, so an export whose config lists fewer still never hands them to the parser as text.
    stops: ClassVar[Tuple[str, ...]] = ("TURN_END",)

    def __init__(self, tokenizer: Tokenizer, vocab: Type[Vocab], tools: Optional[Sequence[Dict[str, Any]]] = None, prompt_ids: Sequence[int] = ()):
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.framing = frozenset(vocab.ids(FRAMING))
        self.schemas = ToolSchemas(tools)
        self.reasoning: List[str] = []
        self.content: List[str] = []
        self.tool_calls: List[Dict[str, Any]] = []
        self._out: List[Dict[str, Any]] = []
        self.bucket: Optional[str] = None
        self.stream: Optional[TextStream] = None
        self.capture: Optional[List[int]] = None  # ids of a slice read whole (tool call, header)
        self.capture_kind: Optional[str] = None
        self.capture_prompt = 0  # leading ids of the capture that came from the prompt, not the model
        self.start(list(int(i) for i in prompt_ids))

    # ------------------------------------------------------------------------------------------ hooks
    def start(self, prompt_ids: List[int]) -> None:
        self.open_text(CONTENT)

    def on_token(self, token: Vocab) -> bool:
        return False

    def on_capture_end(self, ids: List[int], kind: str) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------ public API
    def feed(self, token_ids: Sequence[int]) -> List[Dict[str, Any]]:
        for token_id in token_ids:
            token_id = int(token_id)
            token = self.vocab.of(token_id)
            if token is not None and self.on_token(token):
                continue
            if self.capture is not None:
                self.capture.append(token_id)
            elif self.stream is not None:
                self._text(self.bucket, self.stream.push(token_id))
        return self._drain()

    def finish(self, stopped: bool = True) -> List[Dict[str, Any]]:
        """End of generation. ``stopped``: it ended on a stop token (not the token limit or a cancel), which closes
        a slice that the stop token terminates in this format. Any other unclosed slice is handed back as content."""
        if self.capture is not None:
            if stopped and self.capture_kind in self.closed_by_stop:
                self.end_capture()
            else:
                self.capture_as_content()
        self.close_text()
        return self._drain()

    def message(self) -> Dict[str, Any]:
        out: Dict[str, Any] = {"role": "assistant", "content": "".join(self.content) or None}
        if self.reasoning:
            out["reasoning_content"] = "".join(self.reasoning)
        if self.tool_calls:
            out["tool_calls"] = [{k: v for k, v in call.items() if k != "index"} for call in self.tool_calls]
        return out

    @property
    def finish_reason(self) -> str:
        return "tool_calls" if self.tool_calls else "stop"

    # ------------------------------------------------------------------------------------------ helpers
    def open_text(self, bucket: str) -> None:
        self.close_text()
        self.bucket = bucket
        self.stream = TextStream(self.tokenizer, self.framing)

    def close_text(self) -> None:
        if self.stream is not None:
            self._text(self.bucket, self.stream.close())
        self.stream = None

    def begin_capture(self, kind: str, prompt_ids: Optional[List[int]] = None) -> None:
        """Start reading a slice whole; ``prompt_ids`` are its first ids when the prompt opened it."""
        self.close_text()
        self.capture, self.capture_kind = list(prompt_ids or []), kind
        self.capture_prompt = len(self.capture)

    def capture_as_content(self) -> None:
        """Abandon the slice: what the model generated of it is content."""
        ids = (self.capture or [])[self.capture_prompt :]
        self.capture = self.capture_kind = None
        self._text(CONTENT, self.raw(ids))

    def end_capture(self) -> None:
        ids, kind = self.capture or [], self.capture_kind
        self.capture = self.capture_kind = None
        self.on_capture_end(ids, kind)

    def raw(self, ids: List[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=False)

    def emit_calls(self, parse, ids: List[int], *args) -> None:
        """Read a tool-call slice's payload; on failure the slice goes to content verbatim."""
        try:
            calls: List[Call] = parse(*args)
        except ToolCallError as exc:
            logger.warning("Unparseable tool call (%s); returning it as content", exc)
            self._text(CONTENT, self.raw(ids))
            return
        for name, arguments in calls:
            call = openai_tool_call(len(self.tool_calls), name, arguments)
            self.tool_calls.append(call)
            self._out.append({"tool_calls": [call]})

    def _text(self, bucket: Optional[str], text: str) -> None:
        if not text or bucket is None:
            return
        (self.reasoning if bucket == REASONING else self.content).append(text)
        if self._out and set(self._out[-1]) == {bucket}:
            self._out[-1][bucket] += text
        else:
            self._out.append({bucket: text})

    def _drain(self) -> List[Dict[str, Any]]:
        out, self._out = self._out, []
        return out

    def last_index(self, ids: List[int], name: str) -> int:
        """Index of the last ``vocab`` member ``name`` in ``ids`` (-1: absent, or the architecture lacks it)."""
        member = self.vocab.get(name)
        if member is None:
            return -1
        return max((i for i, t in enumerate(ids) if t == member), default=-1)

    def left_open(self, prompt_ids: List[int], open_name: str, close_name: str) -> bool:
        """Whether the prompt leaves an ``open_name`` block unclosed (the template opened it for the model)."""
        return self.last_index(prompt_ids, open_name) > self.last_index(prompt_ids, close_name)


# ================================================================================================ formats
class ThinkToolParser(OutputParser):
    """``<think>...</think>`` reasoning and ``<tool_call>...</tool_call>`` calls (Qwen / MiniCPM / LFM families).
    An architecture without those tokens (MiniCPM-V 2.6) has only content."""

    def start(self, prompt_ids: List[int]) -> None:
        self.open_text(REASONING if self.left_open(prompt_ids, "THINK_OPEN", "THINK_CLOSE") else CONTENT)

    def on_token(self, token: Vocab) -> bool:
        if self.capture is not None:
            if token.name == "TOOL_CALL_CLOSE":
                self.end_capture()
                return True
            return False
        if token.name == "THINK_OPEN":
            self.open_text(REASONING)
        elif token.name == "THINK_CLOSE":
            if self.bucket == REASONING:
                self.open_text(CONTENT)
        elif token.name == "TOOL_CALL_OPEN" and self.vocab.get("TOOL_CALL_CLOSE") is not None:
            self.begin_capture("tool")
        else:
            return False
        return True

    def on_capture_end(self, ids: List[int], kind: str) -> None:
        self.emit_calls(self.parse_tool, ids, self.raw(ids))
        self.open_text(CONTENT)

    def parse_tool(self, text: str) -> List[Call]:
        raise NotImplementedError


class HermesParser(ThinkToolParser):
    """Tool calls as JSON objects."""

    def parse_tool(self, text: str) -> List[Call]:
        return parse_hermes(text)


class QwenXMLParser(ThinkToolParser):
    """Tool calls as ``<function=...><parameter=...>`` XML."""

    def parse_tool(self, text: str) -> List[Call]:
        return parse_qwen_xml(text, self.schemas)


class Gemma4Parser(OutputParser):
    """``<|channel>NAME NEWLINE ... <channel|>`` reasoning (the channel name, ``thought``, runs up to the first
    ``NEWLINE`` id and is not text) and ``<|tool_call>call:NAME{...}<tool_call|>`` calls whose strings are fenced by
    the ``<|"|>`` id."""

    required = ("CHANNEL_OPEN", "CHANNEL_CLOSE", "TOOL_CALL_OPEN", "TOOL_CALL_CLOSE", "STRING_DELIMITER", "NEWLINE")
    #: ``<|tool_response>`` after a call hands the turn to the tool (Gemma 4's released configs stop on it).
    stops = ("TURN_END", "TOOL_RESPONSE_OPEN")

    def start(self, prompt_ids: List[int]) -> None:
        if not self.left_open(prompt_ids, "CHANNEL_OPEN", "CHANNEL_CLOSE"):
            self.open_text(CONTENT)
        elif self.last_index(prompt_ids, "NEWLINE") > self.last_index(prompt_ids, "CHANNEL_OPEN"):
            self.open_text(REASONING)
        else:
            self.begin_capture("channel", prompt_ids[self.last_index(prompt_ids, "CHANNEL_OPEN") + 1 :])

    def on_token(self, token: Vocab) -> bool:
        if self.capture_kind == "channel":
            if token.name in ("NEWLINE", "CHANNEL_CLOSE"):
                self.capture = self.capture_kind = None  # the channel name
                self.open_text(REASONING if token.name == "NEWLINE" else CONTENT)
                return True
            return False
        if self.capture is not None:
            if token.name == "TOOL_CALL_CLOSE":
                self.end_capture()
                return True
            return False
        if token.name == "CHANNEL_OPEN":
            self.begin_capture("channel")
        elif token.name == "CHANNEL_CLOSE":
            if self.bucket == REASONING:
                self.open_text(CONTENT)
        elif token.name == "TOOL_CALL_OPEN":
            self.begin_capture("tool")
        else:
            return False
        return True

    def on_capture_end(self, ids: List[int], kind: str) -> None:
        delimiter = int(self.vocab.STRING_DELIMITER)
        pieces, current = [], []
        for token_id in ids:
            if token_id == delimiter:
                pieces.append(current)
                current = []
            else:
                current.append(token_id)
        pieces.append(current)
        self.emit_calls(parse_gemma4, ids, [self.raw(p) for p in pieces])
        self.open_text(CONTENT)


class MuseGlimmerParser(OutputParser):
    """Header-routed messages: ``<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>``. The recipient is the ids
    after the header's last ``TO`` id: ``TO_SELF`` is reasoning, ``TO_USER`` (or no recipient) content, anything
    else a tool message whose body holds ``<atem:invoke>`` calls."""

    required = ("HEADER_START", "HEADER_END", "MESSAGE_END", "TURN_END", "TO", "TO_SELF", "TO_USER")
    closed_by_stop = ("tool",)

    def start(self, prompt_ids: List[int]) -> None:
        if self.left_open(prompt_ids, "HEADER_START", "HEADER_END"):
            self.begin_capture("header", prompt_ids[self.last_index(prompt_ids, "HEADER_START") + 1 :])
        else:
            self.open_text(CONTENT)

    def on_token(self, token: Vocab) -> bool:
        if token.name == "HEADER_START":
            if self.capture is not None:
                self.capture_as_content()
            self.begin_capture("header")
        elif token.name == "HEADER_END" and self.capture_kind == "header":
            self.end_capture()
        elif token.name in ("MESSAGE_END", "TURN_END"):
            if self.capture_kind == "tool":
                self.end_capture()
            elif self.capture is not None:
                self.capture_as_content()
            self.close_text()
            self.bucket = None
        else:
            return False
        return True

    def on_capture_end(self, ids: List[int], kind: str) -> None:
        if kind == "header":
            to = self.last_index(ids, "TO")
            recipient = ids[to + 1 :] if to >= 0 else []
            if recipient == [int(self.vocab.TO_SELF)]:
                self.open_text(REASONING)
            elif not recipient or recipient == [int(self.vocab.TO_USER)]:
                self.open_text(CONTENT)
            else:
                self.begin_capture("tool")
        else:
            self.emit_calls(parse_atem_xml, ids, self.raw(ids), self.schemas)

    def feed(self, token_ids: Sequence[int]) -> List[Dict[str, Any]]:
        # Ids outside any message (after <|eom|>, before the next header) are content.
        if self.bucket is None and self.capture is None:
            self.open_text(CONTENT)
        return super().feed(token_ids)


# ================================================================================================ registry
PARSERS: Dict[str, type] = {
    **dict.fromkeys(("qwen3_vl", "minicpmv", "minicpmo"), HermesParser),  # minicpmv covers 2.6 and 4.5 (config "version")
    **dict.fromkeys(
        ("qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_exp", "qwen4_moe", "lfm3_vl", "lfm3_omni", "minicpmv4_6", "minicpm_ocr", "minicpmv4_7"),
        QwenXMLParser,
    ),
    **dict.fromkeys(("gemma4", "gemma4_unified"), Gemma4Parser),
    "muse_glimmer": MuseGlimmerParser,
}


def parser_class(model_type: Optional[str]) -> type:
    cls = PARSERS.get(model_type or "")
    if cls is None:
        raise ValueError(f"No output parser for model_type {model_type!r}")
    return cls


class OutputFormat:
    """A model's output parser class bound to its ``Vocab``; ``parser`` makes one per request."""

    def __init__(self, tokenizer: Tokenizer, vocab: Type[Vocab], model_type: Optional[str]):
        self.tokenizer = tokenizer
        self.vocab = vocab
        self.cls = parser_class(model_type)
        missing = [name for name in self.cls.required if vocab.get(name) is None]
        if missing:
            raise VocabularyError(f"{vocab.__name__} lacks {missing}, which {self.cls.__name__} needs")
        self.stop_token_ids = frozenset(vocab.ids(self.cls.stops))

    def parser(self, tools: Optional[Sequence[Dict[str, Any]]] = None, prompt_ids: Sequence[int] = ()) -> OutputParser:
        return self.cls(self.tokenizer, self.vocab, tools, prompt_ids)
