import json
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List, Optional

import pytest  # type: ignore[import]
from fastapi.responses import StreamingResponse

import src.server.routes.openai as openai_routes
from src.server.schemas.registration import ModelType
from src.server.schemas.requests_openai import (
    OpenAIChatCompletionRequest,
    OpenAICompletionRequest,
)

# A realistic OpenVINO GenAI PerfMetrics-derived metrics dict, as produced by
# OVGenAI_LLM.collect_metrics / OVGenAI_VLM.collect_metrics.
FULL_METRICS: Dict[str, Any] = {
    "load_time (s)": 1.0,
    "ttft (s)": 0.25,
    "tpot (ms)": 20.0,
    "prefill_throughput (tokens/s)": 24.0,
    "decode_throughput (tokens/s)": 50.0,
    "decode_duration (s)": 0.35,
    "input_token": 10,
    "new_input_tokens": 6,
    "prefix_cache_hit_tokens": 4,
    "new_token": 5,
    "total_token": 15,
    "stream": False,
}


class _DummyRequest:
    async def is_disconnected(self) -> bool:
        return False


class _FakeRegistry:
    """Minimal registry stand-in: one loaded LLM record."""

    def __init__(self, model_name: str = "demo-model") -> None:
        class _Lock:
            async def __aenter__(self) -> "_Lock":
                return self

            async def __aexit__(self, *exc: Any) -> bool:
                return False

        self._lock = _Lock()
        self._models = {
            "fake-id": SimpleNamespace(
                model_name=model_name,
                model_type=ModelType("llm"),
                tool_call_parser=None,
                model_config_blocks={},
            )
        }


def _extract_sse_payloads(chunks: List[bytes]) -> List[str]:
    payloads: List[str] = []
    for chunk in chunks:
        for line in chunk.decode().splitlines():
            if line.startswith("data: "):
                payloads.append(line[6:])
    return payloads


# ---- _build_timings unit tests ----


def test_build_timings_full_metrics() -> None:
    timings = openai_routes._build_timings(FULL_METRICS)

    assert timings == {
        "cache_n": 4,
        "prompt_n": 6,
        "prompt_ms": 250.0,
        # 250 ms / 6 tokens = 41.666... -> 41.667
        "prompt_per_token_ms": 41.667,
        "prompt_per_second": 24.0,
        "predicted_n": 5,
        # tpot 20 ms * 5 tokens = 100 ms
        "predicted_ms": 100.0,
        "predicted_per_token_ms": 20.0,
        "predicted_per_second": 50.0,
    }


def test_build_timings_without_prefix_cache() -> None:
    metrics = dict(FULL_METRICS)
    metrics["prefix_cache_hit_tokens"] = 0
    metrics["new_input_tokens"] = 10
    timings = openai_routes._build_timings(metrics)

    assert timings["cache_n"] == 0
    assert timings["prompt_n"] == 10
    # prompt_ms / prompt_n = 250 / 10 = 25 ms/token -> 40 tokens/s
    assert timings["prompt_per_token_ms"] == 25.0
    assert timings["prompt_per_second"] == 40.0


def test_build_timings_falls_back_to_input_minus_cache() -> None:
    metrics = dict(FULL_METRICS)
    del metrics["new_input_tokens"]
    timings = openai_routes._build_timings(metrics)

    # new_input_tokens missing -> prompt_n = input_token - prefix_cache_hit_tokens
    assert timings["cache_n"] == 4
    assert timings["prompt_n"] == 6


def test_build_timings_tokens_only_are_never_none() -> None:
    # Some paths (e.g. test doubles, non-perf engines) only report token counts.
    # The timings object must still be a plain dict of zeros/counts, never None,
    # so streaming clients that merge it stay safe.
    metrics: Dict[str, Any] = {"input_token": 4, "new_token": 6, "total_token": 10}
    timings = openai_routes._build_timings(metrics)

    assert timings["cache_n"] == 0
    assert timings["prompt_n"] == 4
    assert timings["predicted_n"] == 6
    for key in (
        "prompt_ms",
        "prompt_per_token_ms",
        "prompt_per_second",
        "predicted_ms",
        "predicted_per_token_ms",
        "predicted_per_second",
    ):
        assert timings[key] == 0.0
    assert all(value is not None for value in timings.values())


def test_build_timings_fallback_to_decode_duration() -> None:
    # No `tpot (ms)`: derive the generation total from generate duration minus TTFT.
    metrics: Dict[str, Any] = {
        "input_token": 10,
        "new_token": 5,
        "ttft (s)": 0.25,           # 250 ms to first token
        "decode_duration (s)": 0.65,  # 650 ms total -> 400 ms decode phase
    }
    timings = openai_routes._build_timings(metrics)

    assert timings["prompt_ms"] == 250.0
    # 650 - 250 = 400 ms across 5 tokens = 80 ms/token -> 12.5 tokens/s
    assert timings["predicted_ms"] == 400.0
    assert timings["predicted_per_token_ms"] == 80.0
    assert timings["predicted_per_second"] == 12.5


def test_build_timings_fallback_to_decode_throughput() -> None:
    # No per-token metric and no decode duration: report the measured throughput.
    metrics: Dict[str, Any] = {
        "input_token": 3,
        "new_token": 0,
        "decode_throughput (tokens/s)": 42.5,
    }
    timings = openai_routes._build_timings(metrics)

    assert timings["predicted_per_second"] == 42.5


def test_build_timings_ignores_non_numeric_values() -> None:
    metrics: Dict[str, Any] = {
        "input_token": "10",
        "new_token": True,
        "ttft (s)": None,
        "tpot (ms)": "fast",
    }
    timings = openai_routes._build_timings(metrics)

    assert timings["prompt_n"] == 0
    assert timings["predicted_n"] == 0
    assert all(value is not None for value in timings.values())


# ---- route tests: timings present in responses ----


@pytest.mark.asyncio
async def test_chat_completions_non_streaming_includes_timings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Workers:
        async def generate(self, model_name: str, generation_config: Any) -> Dict[str, Any]:
            return {"text": "hello", "metrics": FULL_METRICS}

    monkeypatch.setattr(openai_routes, "_workers", _Workers())
    monkeypatch.setattr(openai_routes, "_registry", _FakeRegistry())

    request = OpenAIChatCompletionRequest(
        model="demo-model",
        messages=[{"role": "user", "content": "Hi"}],
        stream=False,
    )

    response = await openai_routes.openai_chat_completions(request, _DummyRequest())

    assert response["timings"] == openai_routes._build_timings(FULL_METRICS)
    assert response["timings"]["predicted_per_second"] == 50.0
    assert response["usage"]["completion_tokens"] == 5


@pytest.mark.asyncio
async def test_chat_completions_streaming_includes_timings_in_final_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Workers:
        async def stream_generate(self, model_name: str, generation_config: Any) -> AsyncIterator[Any]:
            yield "hello"
            yield {"metrics": FULL_METRICS}

        async def infer_cancel(self, request_id: str) -> None:
            return None

    monkeypatch.setattr(openai_routes, "_workers", _Workers())
    monkeypatch.setattr(openai_routes, "_registry", _FakeRegistry())

    request = OpenAIChatCompletionRequest(
        model="demo-model",
        messages=[{"role": "user", "content": "Hi"}],
        stream=True,
    )

    response = await openai_routes.openai_chat_completions(request, _DummyRequest())
    assert isinstance(response, StreamingResponse)

    chunks: List[bytes] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)

    payloads = [json.loads(p) for p in _extract_sse_payloads(chunks) if p != "[DONE]"]
    final = payloads[-1]
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["timings"] == openai_routes._build_timings(FULL_METRICS)
    # Intermediate content chunks must not carry timings (final chunk only).
    earlier = payloads[:-1]
    assert all("timings" not in p for p in earlier)


@pytest.mark.asyncio
async def test_completions_non_streaming_includes_timings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Workers:
        async def generate(self, model_name: str, generation_config: Any) -> Dict[str, Any]:
            return {"text": "hello", "metrics": FULL_METRICS}

    monkeypatch.setattr(openai_routes, "_workers", _Workers())
    monkeypatch.setattr(openai_routes, "_registry", _FakeRegistry())

    request = OpenAICompletionRequest(
        model="demo-model",
        prompt="Hi",
        stream=False,
    )

    response = await openai_routes.openai_completions(request, _DummyRequest())

    assert response["timings"] == openai_routes._build_timings(FULL_METRICS)
    assert response["timings"]["prompt_n"] == 6


@pytest.mark.asyncio
async def test_completions_streaming_includes_timings_in_final_chunk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class _Workers:
        async def stream_generate(self, model_name: str, generation_config: Any) -> AsyncIterator[Any]:
            yield "hello"
            yield {"metrics": FULL_METRICS}

        async def infer_cancel(self, request_id: str) -> None:
            return None

    monkeypatch.setattr(openai_routes, "_workers", _Workers())
    monkeypatch.setattr(openai_routes, "_registry", _FakeRegistry())

    request = OpenAICompletionRequest(
        model="demo-model",
        prompt="Hi",
        stream=True,
    )

    response = await openai_routes.openai_completions(request, _DummyRequest())
    assert isinstance(response, StreamingResponse)

    chunks: List[bytes] = []
    async for chunk in response.body_iterator:
        chunks.append(chunk)

    payloads = [json.loads(p) for p in _extract_sse_payloads(chunks) if p != "[DONE]"]
    final = payloads[-1]
    assert final["choices"][0]["finish_reason"] == "stop"
    assert final["timings"] == openai_routes._build_timings(FULL_METRICS)
    earlier = payloads[:-1]
    assert all("timings" not in p for p in earlier)
