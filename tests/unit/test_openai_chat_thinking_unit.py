"""Route-level regression for config.yaml thinking defaults (#220).

The chat route must derive ``enable_thinking`` from the *merged* generation
config (config.yaml sampler_config under the request), not from the raw request
kwargs alone, so a model-level ``enable_thinking: false`` is honored.
"""
import asyncio
from types import SimpleNamespace
from typing import ClassVar
from unittest.mock import AsyncMock, MagicMock

import pytest  # type: ignore[import]

import src.server.routes.openai as openai_module
from src.server.schemas.requests_openai import OpenAIChatCompletionRequest


class _SpyParser:
    """Records the enable_thinking the route passes to the stream parser."""

    instances: ClassVar[list["_SpyParser"]] = []

    def __init__(self, tools, enable_thinking: bool = True):
        self.tools = tools
        self.enable_thinking = enable_thinking
        _SpyParser.instances.append(self)

    def feed(self, item):
        return []

    def finish(self):
        return []


async def _empty_stream(*args, **kwargs):
    if False:  # pragma: no cover - makes this an async generator
        yield None


def _run_chat(monkeypatch: pytest.MonkeyPatch, defaults: dict, request_kwargs: dict | None):
    _SpyParser.instances = []

    fake_record = SimpleNamespace(
        model_name="qwen",
        tool_call_parser=SimpleNamespace(value="qwen35"),
    )
    fake_registry = SimpleNamespace(
        _lock=asyncio.Lock(),
        _models={"qwen": fake_record},
    )
    monkeypatch.setattr(openai_module, "_registry", fake_registry)
    monkeypatch.setattr(openai_module, "_record_defaults", lambda name: defaults)
    monkeypatch.setattr(
        openai_module,
        "_workers",
        SimpleNamespace(stream_generate=_empty_stream),
    )
    monkeypatch.setattr(openai_module.qwen35, "Qwen35StreamParser", _SpyParser)

    request = OpenAIChatCompletionRequest(
        model="qwen",
        stream=True,
        messages=[{"role": "user", "content": "hello"}],
        chat_template_kwargs=request_kwargs,
    )
    raw_request = MagicMock()
    raw_request.is_disconnected = AsyncMock(return_value=False)

    async def _drive():
        response = await openai_module.openai_chat_completions(request, raw_request)
        async for _chunk in response.body_iterator:
            pass

    asyncio.run(_drive())
    assert len(_SpyParser.instances) == 1
    return _SpyParser.instances[0].enable_thinking


def test_route_honors_config_default_false_without_request_kwargs_220(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    enabled = _run_chat(
        monkeypatch,
        defaults={"chat_template_kwargs": {"enable_thinking": False}},
        request_kwargs={},
    )
    assert enabled is False


def test_route_request_true_overrides_config_false_220(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    enabled = _run_chat(
        monkeypatch,
        defaults={"chat_template_kwargs": {"enable_thinking": False}},
        request_kwargs={"enable_thinking": True},
    )
    assert enabled is True
