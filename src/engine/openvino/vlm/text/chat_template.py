"""Chat templates rendered and tokenized without transformers.

Rendering uses the same sandboxed jinja environment as transformers (``trim_blocks``, ``lstrip_blocks``,
``loopcontrols``, the non-escaping ``tojson`` filter, ``raise_exception``, ``strftime_now``, a guarded ``dict`` and
``namespace``), so a template renders to the same string.

User-supplied strings never produce control tokens: before rendering, every control token inside a message, tool
or template kwarg is wrapped in private-use markers. After rendering, the template's own (unmarked) added tokens
are the boundaries; a stretch of text between two of them that holds a marked token is encoded as one plain run,
the way the model saw such text in training. (Qwen4's reference encoder, ``encoding_qwen4.py``, tokenizes every
data segment with special tokens off: ``"lists. <think>"`` is ``' <' 'think' '>'``. Cutting the spelling out on
its own, as transformers' ``sanitize_control_tokens`` does, gives ``' ' '<th' 'ink' '>'``, a sequence the model
never saw.) Text that mentions a model's own special tokens can never open a media slot, a turn or a tool call.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, List, Optional, Sequence, Tuple

import jinja2
import jinja2.ext
import jinja2.meta
import jinja2.nodes
from jinja2.sandbox import ImmutableSandboxedEnvironment

from src.engine.openvino.vlm.text.tokenizer import Tokenizer

MARK_START = "\U000f0000"
MARK_END = "\U000f0001"
_REASONING_FIELDS = ("reasoning_content", "thinking", "reasoning")


class ChatTemplateError(ValueError):
    pass


# ------------------------------------------------------------------------------------------------- environment
class _GenerationTag(jinja2.ext.Extension):
    """``{% generation %}`` blocks (assistant-mask templates) render their body unchanged."""

    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return jinja2.nodes.CallBlock(self.call_method("_render"), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


class _TemplateDict:
    def __call__(self, *args, **kwargs):
        return dict(*args, **kwargs)

    def fromkeys(self, *args, **kwargs):
        return dict.fromkeys(*args, **kwargs)


class _Namespace(jinja2.utils.Namespace):
    def __init__(*args, **kwargs):  # noqa: N805 - same trick as jinja2.utils.Namespace
        self, args = args[0], args[1:]
        attrs = dict(*args, **kwargs)
        for name in attrs:
            _Namespace._check(name)
        jinja2.utils.Namespace.__init__(self, attrs)

    def __setitem__(self, name, value):
        _Namespace._check(name)
        jinja2.utils.Namespace.__setitem__(self, name, value)

    @staticmethod
    def _check(name):
        if isinstance(name, str) and name.startswith("_"):
            raise jinja2.exceptions.SecurityError(f"Chat templates cannot store underscore-prefixed attributes, got {name!r}")


def _raise(message):
    raise jinja2.exceptions.TemplateError(message)


def _tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)


def clock() -> datetime:
    """The time ``strftime_now`` renders (templates such as Muse Glimmer's write today's date); tests pin it."""
    return datetime.now()


@lru_cache(maxsize=32)
def _compile(source: str) -> jinja2.Template:
    env = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True, extensions=[_GenerationTag, jinja2.ext.loopcontrols])
    env.filters["tojson"] = _tojson
    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda fmt: clock().strftime(fmt)
    env.globals["dict"] = _TemplateDict()
    env.globals["namespace"] = _Namespace
    return env.from_string(source)


@lru_cache(maxsize=32)
def _literal_text(source: str) -> str:
    """Every literal string of the template, joined with NUL so a search cannot match across two of them."""
    env = _compile(source).environment
    ast = env.parse(source)
    literals = {node.data for node in ast.find_all(jinja2.nodes.TemplateData)}
    literals |= {node.value for node in ast.find_all(jinja2.nodes.Const) if isinstance(node.value, str)}
    return "\0".join(literals)


# ------------------------------------------------------------------------------------------------- loading
def load_chat_template(model_dir: str | Path, tokenizer_config: Optional[dict] = None, name: Optional[str] = None) -> Optional[str]:
    """The checkpoint's chat template, in the order transformers resolves it for a processor: ``chat_template.jinja``,
    ``chat_template.json``, ``processor_config.json``, then the tokenizer's (a string, or named templates of which
    ``name`` or ``default`` is used)."""
    model_dir = Path(model_dir)
    jinja_file = model_dir / "chat_template.jinja"
    if jinja_file.is_file():
        return jinja_file.read_text(encoding="utf-8")
    for file in ("chat_template.json", "processor_config.json"):
        path = model_dir / file
        if path.is_file():
            value = json.loads(path.read_text(encoding="utf-8")).get("chat_template")
            if isinstance(value, str):
                return value
    if tokenizer_config is None:
        path = model_dir / "tokenizer_config.json"
        tokenizer_config = json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    value = tokenizer_config.get("chat_template")
    if isinstance(value, list):
        named = {entry.get("name"): entry.get("template") for entry in value if isinstance(entry, dict)}
        value = named.get(name) if name else None
        value = value or named.get("default")
    return value if isinstance(value, str) else None


# ------------------------------------------------------------------------------------------------- template
def _plain(value: Any) -> Any:
    """Deep copy of JSON-like data (dicts, lists, scalars), so rendering never touches the caller's messages."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    return value


def _alias_reasoning(messages: List[dict]) -> List[dict]:
    out = []
    for message in messages:
        reasoning = next((message[key] for key in _REASONING_FIELDS if message.get(key) is not None), None)
        if reasoning is not None:
            message = {"thinking": reasoning, **message, "reasoning_content": reasoning}
        out.append(message)
    return out


@dataclass
class RenderedPrompt:
    """A rendered chat. ``text`` still carries the control-token markers; :meth:`ChatTemplate.encode` consumes it."""

    text: str

    @property
    def visible(self) -> str:
        """The prompt as a person reads it (markers removed)."""
        return self.text.replace(MARK_START, "").replace(MARK_END, "")


class ChatTemplate:
    def __init__(
        self, source: str, tokenizer: Tokenizer, control_tokens: Optional[Sequence[str]] = None, boundary_tokens: Sequence[str] = ()
    ):
        """``boundary_tokens``: added tokens the architecture slices sequences at (its ``Vocab`` members). They are
        control tokens whatever the template does with them: a template that never writes ``<think>`` (an Instruct
        model sharing a Thinking model's vocabulary) must still not let message text produce its id."""
        self.source = source
        self.tokenizer = tokenizer
        self._template = _compile(source)
        if control_tokens is None:
            control_tokens = self.default_control_tokens()
        longest_first = sorted(set(control_tokens) | set(boundary_tokens), key=len, reverse=True)
        self.control_tokens = tuple(longest_first)
        self._control_re = re.compile("|".join(map(re.escape, longest_first)) or "(?!)")
        all_added = sorted(tokenizer.added_tokens, key=len, reverse=True)
        added_re = "|".join(map(re.escape, all_added)) or "(?!)"
        self._markers_re = re.compile(f"{MARK_START}({added_re}){MARK_END}|[{MARK_START}{MARK_END}]")
        # A marked added token, a template-written added token, or a lone marker.
        self._scan_re = re.compile(f"{MARK_START}({added_re}){MARK_END}|({added_re})|[{MARK_START}{MARK_END}]")

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, tokenizer: Tokenizer, boundary_tokens: Sequence[str] = ()) -> "ChatTemplate":
        source = load_chat_template(model_dir, tokenizer.config)
        if source is None:
            raise ChatTemplateError(f"{model_dir} has no chat template")
        control = tokenizer.config.get("chat_control_tokens")
        if control is not None:
            control = [t.content for t in tokenizer.added_tokens.values() if t.special or t.content in set(control)]
        return cls(source, tokenizer, control, boundary_tokens)

    def default_control_tokens(self) -> List[str]:
        """Special added tokens, plus non-whitespace added tokens the template writes itself."""
        literal = _literal_text(self.source)
        return [
            t.content for t in self.tokenizer.added_tokens.values() if t.special or (t.content in literal and not t.content.isspace())
        ]

    @property
    def variables(self) -> frozenset:
        env = self._template.environment
        return frozenset(jinja2.meta.find_undeclared_variables(env.parse(self.source)))

    # ------------------------------------------------------------------------------------------ marking
    def mark(self, value: Any) -> Any:
        """Wrap every control token in user-supplied strings (recursively; dict keys untouched) with markers."""
        if isinstance(value, str):
            value = value.replace(MARK_START, "").replace(MARK_END, "")
            return self._control_re.sub(f"{MARK_START}\\g<0>{MARK_END}", value)
        if isinstance(value, dict):
            return {key: self.mark(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.mark(item) for item in value]
        return value

    # ------------------------------------------------------------------------------------------ render / encode
    def render(
        self,
        messages: Sequence[dict],
        tools: Optional[Sequence[dict]] = None,
        documents: Optional[Sequence[dict]] = None,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> RenderedPrompt:
        messages = self.mark(_alias_reasoning(_plain(list(messages))))
        for message in messages:
            if not isinstance(message, dict):
                raise ChatTemplateError(f"Chat messages must be dicts, got {message!r}")
        variables = {
            **self.tokenizer.special_tokens_map,
            **self.mark(_plain(kwargs)),
        }
        try:
            text = self._template.render(
                messages=messages,
                tools=self.mark(_plain(list(tools))) if tools else None,
                documents=self.mark(_plain(list(documents))) if documents else None,
                add_generation_prompt=add_generation_prompt,
                **variables,
            )
        except jinja2.exceptions.TemplateError as exc:
            raise ChatTemplateError(f"chat template failed: {exc}") from exc
        return RenderedPrompt(text)

    def encode(self, text: str) -> List[int]:
        """Encode a rendered (marked) prompt. The template's added tokens split it into runs; a run holding a marked
        token (or a lone marker left by a template string method) is encoded as plain text in one piece, every
        other stretch normally."""
        tok = self.tokenizer
        segments: List[Tuple[str, bool, List[str]]] = []  # (text, plain, marked tokens in it)
        run, marked, plain = [], [], False

        def close_run() -> None:
            nonlocal run, marked, plain
            if run:
                segments.append(("".join(run), plain, marked))
            run, marked, plain = [], [], False

        position = 0
        for match in self._scan_re.finditer(text):
            run.append(text[position : match.start()])
            position = match.end()
            if match.group(1) is not None:  # marked: data
                run.append(match.group(1))
                marked.append(match.group(1))
                plain = True
            elif match.group(2) is not None:  # the template's own token: a boundary
                close_run()
                segments.append((match.group(2), False, []))
            else:  # lone marker
                plain = True
        run.append(text[position:])
        close_run()

        # Consecutive normal segments are encoded together, as one string.
        ids: List[int] = []
        pending: List[str] = []

        def encode(piece: str, as_text: bool) -> List[int]:
            if not ids:
                return tok.encode_plain(piece) if as_text else tok.encode(piece)
            return tok.encode_piece(piece, plain=as_text)

        for piece, as_text, tokens in segments:
            if not as_text:
                pending.append(piece)
                continue
            if pending:
                ids += encode("".join(pending), False)
                pending = []
            piece_ids = encode(piece, True)
            forged = [t for t in tokens if tok.token_to_id(t) in piece_ids]
            if forged:
                raise ChatTemplateError(f"Can't encode {forged[0]!r} as plain text: the tokenizer produces it from text")
            ids += piece_ids
        if pending:
            ids += encode("".join(pending), False)
        return ids

    def unmarked_spans(self, text: str, token: str) -> List[Tuple[int, int]]:
        """``(start, end)`` of every occurrence of ``token`` in a rendered prompt that the template wrote (not one
        coming from user text, which is marked)."""
        spans = []
        masked = self._markers_re.sub(lambda m: "\0" * len(m.group(0)), text)
        for match in re.finditer(re.escape(token), masked):
            spans.append((match.start(), match.end()))
        return spans

    def replace_unmarked(self, text: str, token: str, replacement: Callable[[int], str]) -> Tuple[str, int]:
        """Replace each template-written ``token`` with ``replacement(i)`` (i counts occurrences)."""
        spans = self.unmarked_spans(text, token)
        out, last = [], 0
        for i, (start, end) in enumerate(spans):
            out.append(text[last:start])
            out.append(replacement(i))
            last = end
        out.append(text[last:])
        return "".join(out), len(spans)
