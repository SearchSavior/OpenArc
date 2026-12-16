"""Generated token ids -> OpenAI chat buckets: ``reasoning_content``, ``content`` and ``tool_calls``.

The sequence is cut at role tokens only (``text.roles``): each architecture registers the single tokens that open
and close its reasoning, tool calls, channels or message headers, and the parser switches buckets when one of those
ids arrives. Text is never searched for a boundary, so a model writing ``<think>`` or ``<tool_call>`` as ordinary
text (several tokens) cannot open a bucket. Inside a tool-call slice, the payload is read by the format's parser.

``feed`` takes ids as they are generated and returns OpenAI streaming deltas (``{"reasoning_content": ...}``,
``{"content": ...}``, ``{"tool_calls": [...]}``); ``finish`` flushes. ``message`` is the complete assistant message.
Tool calls are emitted whole, as one delta each, once their closing token arrives.
"""

from __future__ import annotations

import logging
import re
from typing import Any, ClassVar, Dict, List, Optional, Sequence, Tuple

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
from src.engine.openvino.vlm.text.roles import RoleSpec, RoleTable, TokenRole
from src.engine.openvino.vlm.text.tokenizer import Tokenizer

logger = logging.getLogger(__name__)

REASONING = "reasoning_content"
CONTENT = "content"


class OutputParser:
    """Base: bucket bookkeeping, streaming text and tool-call emission. Formats implement ``on_role`` (return
    ``True`` when the role token was consumed as a boundary) and ``initial_bucket``."""

    role_specs: ClassVar[Tuple[RoleSpec, ...]] = ()
    #: Capture kinds a stop token ends (the stop token itself never reaches the parser).
    closed_by_stop: ClassVar[Tuple[str, ...]] = ()

    def __init__(self, tokenizer: Tokenizer, roles: RoleTable, tools: Optional[Sequence[Dict[str, Any]]] = None, prompt_ids: Sequence[int] = ()):
        self.tokenizer = tokenizer
        self.roles = roles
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

    @classmethod
    def for_model(cls, tokenizer: Tokenizer, tools=None, prompt_ids: Sequence[int] = ()) -> "OutputParser":
        return cls(tokenizer, RoleTable.resolve(tokenizer, cls.role_specs), tools, prompt_ids)

    # ------------------------------------------------------------------------------------------ hooks
    def start(self, prompt_ids: List[int]) -> None:
        self.open_text(CONTENT)

    def on_role(self, role: TokenRole) -> bool:
        return False

    def on_capture_end(self, ids: List[int], kind: str) -> None:
        raise NotImplementedError

    # ------------------------------------------------------------------------------------------ public API
    def feed(self, token_ids: Sequence[int]) -> List[Dict[str, Any]]:
        for token_id in token_ids:
            token_id = int(token_id)
            role = self.roles.role_of(token_id)
            if role is not None and self.on_role(role):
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
    def open_text(self, bucket: str, drop_first_line: bool = False) -> None:
        self.close_text()
        self.bucket = bucket
        self.stream = TextStream(self.tokenizer, strip=True, drop_first_line=drop_first_line)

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
        """Parse a tool-call slice; on failure the slice goes to content verbatim."""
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

    def last_open(self, prompt_ids: List[int], open_role: TokenRole, close_role: TokenRole) -> bool:
        """Whether the prompt leaves an ``open_role`` block unclosed (the template opened it for the model)."""
        open_id, close_id = self.roles.get(open_role), self.roles.get(close_role)
        if open_id is None or close_id is None:
            return False
        last_open = max((i for i, t in enumerate(prompt_ids) if t == open_id), default=-1)
        last_close = max((i for i, t in enumerate(prompt_ids) if t == close_id), default=-1)
        return last_open > last_close


# ================================================================================================ formats
_THINK = (
    RoleSpec.of(TokenRole.THINK_OPEN, "<think>", required=False),
    RoleSpec.of(TokenRole.THINK_CLOSE, "</think>", required=False),
    RoleSpec.of(TokenRole.TOOL_CALL_OPEN, "<tool_call>", required=False),
    RoleSpec.of(TokenRole.TOOL_CALL_CLOSE, "</tool_call>", required=False),
)


class ThinkToolParser(OutputParser):
    """``<think>...</think>`` reasoning and ``<tool_call>...</tool_call>`` calls (Qwen / MiniCPM / LFM families)."""

    role_specs = _THINK

    def start(self, prompt_ids: List[int]) -> None:
        self.open_text(REASONING if self.last_open(prompt_ids, TokenRole.THINK_OPEN, TokenRole.THINK_CLOSE) else CONTENT)

    def on_role(self, role: TokenRole) -> bool:
        if self.capture is not None:
            if role is TokenRole.TOOL_CALL_CLOSE:
                self.end_capture()
                return True
            return False
        if role is TokenRole.THINK_OPEN:
            self.open_text(REASONING)
        elif role is TokenRole.THINK_CLOSE:
            if self.bucket == REASONING:
                self.open_text(CONTENT)
        elif role is TokenRole.TOOL_CALL_OPEN and TokenRole.TOOL_CALL_CLOSE in self.roles:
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
    """``<|channel>thought\\n...<channel|>`` reasoning and ``<|tool_call>call:NAME{...}<tool_call|>`` calls whose
    strings are fenced by the ``<|"|>`` token."""

    role_specs = (
        RoleSpec.of(TokenRole.CHANNEL_OPEN, "<|channel>"),
        RoleSpec.of(TokenRole.CHANNEL_CLOSE, "<channel|>"),
        RoleSpec.of(TokenRole.TOOL_CALL_OPEN, "<|tool_call>"),
        RoleSpec.of(TokenRole.TOOL_CALL_CLOSE, "<tool_call|>"),
        RoleSpec.of(TokenRole.STRING_DELIMITER, '<|"|>'),
    )

    def start(self, prompt_ids: List[int]) -> None:
        if self.last_open(prompt_ids, TokenRole.CHANNEL_OPEN, TokenRole.CHANNEL_CLOSE):
            self.open_text(REASONING, drop_first_line=True)
        else:
            self.open_text(CONTENT)

    def on_role(self, role: TokenRole) -> bool:
        if self.capture is not None:
            if role is TokenRole.TOOL_CALL_CLOSE:
                self.end_capture()
                return True
            return False
        if role is TokenRole.CHANNEL_OPEN:
            self.open_text(REASONING, drop_first_line=True)
        elif role is TokenRole.CHANNEL_CLOSE:
            if self.bucket == REASONING:
                self.open_text(CONTENT)
        elif role is TokenRole.TOOL_CALL_OPEN:
            self.begin_capture("tool")
        else:
            return False
        return True

    def on_capture_end(self, ids: List[int], kind: str) -> None:
        delimiter = self.roles.id(TokenRole.STRING_DELIMITER)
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
    """Header-routed messages: ``<|start|>assistant to=RECIPIENT<|message|>BODY<|eom|>``. ``to=self`` is reasoning,
    ``to=user`` content, any other recipient a tool message whose body holds ``<atem:invoke>`` calls."""

    role_specs = (
        RoleSpec.of(TokenRole.HEADER_START, "<|start|>"),
        RoleSpec.of(TokenRole.HEADER_END, "<|message|>"),
        RoleSpec.of(TokenRole.MESSAGE_END, "<|eom|>"),
        RoleSpec.of(TokenRole.TURN_END, "<|eot|>"),
    )
    recipient = re.compile(r"\bto=([^\s<]+)")
    closed_by_stop = ("tool",)

    def start(self, prompt_ids: List[int]) -> None:
        start_id = self.roles.id(TokenRole.HEADER_START)
        if self.last_open(prompt_ids, TokenRole.HEADER_START, TokenRole.HEADER_END):
            last = max(i for i, t in enumerate(prompt_ids) if t == start_id)
            self.begin_capture("header", prompt_ids[last + 1 :])
        else:
            self.open_text(CONTENT)

    def on_role(self, role: TokenRole) -> bool:
        if role is TokenRole.HEADER_START:
            if self.capture is not None:
                self.capture_as_content()
            self.begin_capture("header")
        elif role is TokenRole.HEADER_END and self.capture_kind == "header":
            self.end_capture()
        elif role in (TokenRole.MESSAGE_END, TokenRole.TURN_END):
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
            match = self.recipient.search(self.raw(ids))
            target = match.group(1) if match else "user"
            if target == "self":
                self.open_text(REASONING)
            elif target == "user":
                self.open_text(CONTENT)
            else:
                self.begin_capture("tool")
        else:
            self.emit_calls(parse_atem_xml, ids, self.raw(ids), self.schemas)

    def feed(self, token_ids: Sequence[int]) -> List[Dict[str, Any]]:
        # Text outside any message (after <|eom|>, before the next header) is content.
        if self.bucket is None and self.capture is None:
            self.open_text(CONTENT)
        return super().feed(token_ids)


# ================================================================================================ registry
PARSERS: Dict[str, type] = {
    **dict.fromkeys(("qwen3_vl", "minicpmv", "minicpmo"), HermesParser),  # minicpmv covers 2.x and 4.5 (config "version")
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
    """A model's output parser class with its role table resolved once; ``parser`` makes one per request."""

    def __init__(self, tokenizer: Tokenizer, model_type: Optional[str]):
        self.tokenizer = tokenizer
        self.cls = parser_class(model_type)
        self.roles = RoleTable.resolve(tokenizer, self.cls.role_specs)

    def parser(self, tools: Optional[Sequence[Dict[str, Any]]] = None, prompt_ids: Sequence[int] = ()) -> OutputParser:
        return self.cls(self.tokenizer, self.roles, tools, prompt_ids)
