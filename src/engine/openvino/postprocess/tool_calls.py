"""Tool-call payload parsers. Each receives one tool-call slice, already cut out of the generated ids at the
architecture's ``Vocab`` ids, and returns the calls in it as ``(name, arguments)``. They raise ``ToolCallError`` on a payload they cannot
read; the parser then hands the raw slice back as content instead of losing it."""

from __future__ import annotations

import json
import re
import uuid
from typing import Any, Dict, List, Optional, Sequence, Tuple

Call = Tuple[str, Dict[str, Any]]


class ToolCallError(ValueError):
    pass


def new_call_id() -> str:
    return f"call_{uuid.uuid4().hex[:24]}"


def openai_tool_call(index: int, name: str, arguments: Dict[str, Any], call_id: Optional[str] = None) -> Dict[str, Any]:
    return {
        "index": index,
        "id": call_id or new_call_id(),
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
    }


# ------------------------------------------------------------------------------------------------ schemas
class ToolSchemas:
    """Parameter schemas of the request's tools, to type the string values of XML-style payloads."""

    def __init__(self, tools: Optional[Sequence[Dict[str, Any]]] = None):
        self.params: Dict[str, Dict[str, Any]] = {}
        for tool in tools or ():
            function = tool.get("function", tool) if isinstance(tool, dict) else {}
            name = function.get("name")
            if name:
                self.params[name] = ((function.get("parameters") or {}).get("properties") or {})

    def coerce(self, function: str, parameter: str, value: str) -> Any:
        schema = self.params.get(function, {}).get(parameter) or {}
        kinds = schema.get("type")
        kinds = [kinds] if isinstance(kinds, str) else list(kinds or [])
        if not kinds or "string" in kinds:
            return value
        text = value.strip()
        for kind in kinds:
            try:
                if kind == "integer":
                    return int(text)
                if kind == "number":
                    number = float(text)
                    return int(number) if number.is_integer() and re.fullmatch(r"-?\d+", text) else number
                if kind == "boolean" and text.lower() in ("true", "false"):
                    return text.lower() == "true"
                if kind == "null" and text.lower() in ("null", "none"):
                    return None
                if kind in ("object", "array"):
                    return json.loads(text)
            except (ValueError, json.JSONDecodeError):
                continue
        return value


def _strip_newline(value: str) -> str:
    """Templates write a value as ``\\n{value}\\n``: drop exactly that framing."""
    if value.startswith("\n"):
        value = value[1:]
    if value.endswith("\n"):
        value = value[:-1]
    return value


# ------------------------------------------------------------------------------------------------ formats
def parse_hermes(text: str) -> List[Call]:
    """``{"name": ..., "arguments": {...}}`` (one object, or a list of them)."""
    try:
        payload = json.loads(text.strip())
    except json.JSONDecodeError as exc:
        raise ToolCallError(f"tool call is not JSON: {exc}") from exc
    calls = []
    for item in payload if isinstance(payload, list) else [payload]:
        if not isinstance(item, dict) or not isinstance(item.get("name"), str):
            raise ToolCallError("tool call has no name")
        arguments = item.get("arguments", item.get("parameters", {}))
        if isinstance(arguments, str):
            try:
                arguments = json.loads(arguments)
            except json.JSONDecodeError as exc:
                raise ToolCallError(f"tool call arguments are not JSON: {exc}") from exc
        if not isinstance(arguments, dict):
            raise ToolCallError("tool call arguments are not an object")
        calls.append((item["name"], arguments))
    return calls


_XML_FUNCTION = re.compile(r"<function=([^>\n]+)>(.*?)(?:</function>|$)", re.DOTALL)
_XML_PARAMETER = re.compile(r"<parameter=([^>\n]+)>(.*?)(?:</parameter>|(?=<parameter=)|$)", re.DOTALL)


def parse_qwen_xml(text: str, schemas: ToolSchemas) -> List[Call]:
    """``<function=NAME><parameter=KEY>\\nVALUE\\n</parameter>...</function>``."""
    calls = []
    for match in _XML_FUNCTION.finditer(text):
        name = match.group(1).strip()
        arguments = {}
        for param in _XML_PARAMETER.finditer(match.group(2)):
            key = param.group(1).strip()
            arguments[key] = schemas.coerce(name, key, _strip_newline(param.group(2)))
        calls.append((name, arguments))
    if not calls:
        raise ToolCallError("tool call has no <function=...>")
    return calls


_ATEM_INVOKE = re.compile(r'<atem:invoke\s+name="([^"]+)"\s*>(.*?)(?:</atem:invoke>|$)', re.DOTALL)
_ATEM_PARAMETER = re.compile(r'<atem:parameter\s+name="([^"]+)"\s*>(.*?)(?:</atem:parameter>|$)', re.DOTALL)


def parse_atem_xml(text: str, schemas: ToolSchemas) -> List[Call]:
    """Muse Glimmer: ``<atem:function_calls><atem:invoke name="N"><atem:parameter name="K">V</atem:parameter>...``."""
    calls = []
    for match in _ATEM_INVOKE.finditer(text):
        name = match.group(1).strip()
        arguments = {}
        for param in _ATEM_PARAMETER.finditer(match.group(2)):
            key = param.group(1).strip()
            arguments[key] = schemas.coerce(name, key, param.group(2))
        calls.append((name, arguments))
    if not calls:
        raise ToolCallError("tool message has no <atem:invoke>")
    return calls


_BARE_KEY = re.compile(r"([{,]\s*)([A-Za-z_][\w\-.]*)(\s*:)")


def parse_gemma4(pieces: Sequence[str]) -> List[Call]:
    """Gemma 4: ``call:NAME{key:<|"|>text<|"|>,n:3,...}``. ``pieces`` alternate syntax and string literals, the
    slice having been split at the string-delimiter token, so a delimiter can never be confused with text."""
    if len(pieces) % 2 == 0:
        raise ToolCallError("unterminated string in tool call")
    head = pieces[0]
    match = re.match(r"\s*call:([^{\s]+)\s*", head)
    if not match:
        raise ToolCallError("tool call does not start with call:NAME")
    name = match.group(1)
    parts = [_BARE_KEY.sub(r'\1"\2"\3', head[match.end() :])]
    for i, piece in enumerate(pieces[1:], start=1):
        parts.append(json.dumps(piece, ensure_ascii=False) if i % 2 else _BARE_KEY.sub(r'\1"\2"\3', piece))
    body = "".join(parts).strip()
    try:
        arguments = json.loads(body) if body else {}
    except json.JSONDecodeError as exc:
        raise ToolCallError(f"tool call arguments do not parse: {exc}") from exc
    if not isinstance(arguments, dict):
        raise ToolCallError("tool call arguments are not an object")
    return [(name, arguments)]
