"""OpenArc's engine for baidu/Unlimited-SVG (image to editable SVG) on OpenVINO (`pipeline.UnlimitedSVGPipeline`).

Served through /v1/chat/completions: `generate_type` yields what the chat route reads from a VLM worker, text
chunks then a metrics dict when streaming, a metrics dict then the whole text otherwise.
"""

from __future__ import annotations

import asyncio
import gc
import logging
import threading
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

from src.engine.openvino.unlimited_svg.pipeline import (
    Generation,
    Prepared,
    UnlimitedSVGPipeline,
)
from src.engine.openvino.unlimited_svg.sampling import Sampler
from src.server.model_registry import ModelRegistry
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig
from src.server.schemas.registration import ModelLoadConfig

logger = logging.getLogger(__name__)


class UnlimitedSVGRequestError(ValueError):
    """A request the model cannot answer (no image, two images, an undecodable image, a prompt past the context)."""


@dataclass
class _Finished:
    """The streaming worker's last queue item: the generation's counters, or what it raised."""

    outcome: Generation | Exception


class OVUnlimitedSVG:
    """An Unlimited-SVG checkpoint exported with `src.engine.openvino.unlimited_svg.export`."""

    def __init__(self, load_config: ModelLoadConfig):
        self.load_config = load_config
        self.pipeline: UnlimitedSVGPipeline | None = None
        self._active_request_id: str | None = None
        self._cancel = threading.Event()
        self._load_time_s = 0.0

    def load_model(self, load_config: ModelLoadConfig) -> None:
        properties = dict(load_config.runtime_config or {})
        if load_config.cache_dir:
            properties["CACHE_DIR"] = load_config.cache_dir
        start = time.perf_counter()
        self.pipeline = UnlimitedSVGPipeline(load_config.model_path, load_config.device, properties)
        self._load_time_s = time.perf_counter() - start
        logger.info(f"[{load_config.model_name}] Unlimited-SVG loaded in {self._load_time_s:.1f}s")

    # ------------------------------------------------------------------ requests

    def prepare(self, config: OVGenAI_GenConfig) -> Prepared:
        """The request's inputs. UnlimitedSVGRequestError for one this model cannot answer: the worker fails that
        request alone and keeps the model loaded."""
        if config.tools:
            raise UnlimitedSVGRequestError("Unlimited-SVG does not call tools")
        if config.response_format and config.response_format.get("type") not in (None, "text"):
            raise UnlimitedSVGRequestError("Unlimited-SVG writes SVG text: response_format is not supported")
        if not config.messages:
            raise UnlimitedSVGRequestError("Unlimited-SVG needs /v1/chat/completions messages with one image")
        try:
            return self.pipeline.prepare(config.messages)
        except ValueError as exc:
            raise UnlimitedSVGRequestError(str(exc)) from exc

    @staticmethod
    def sampler(config: OVGenAI_GenConfig) -> Sampler:
        return Sampler(temperature=config.temperature, top_k=config.top_k, top_p=config.top_p,
                       repetition_penalty=config.repetition_penalty,
                       frequency_penalty=config.frequency_penalty or 0.0,
                       presence_penalty=config.presence_penalty or 0.0, seed=config.seed)

    def _run(self, prepared: Prepared, config: OVGenAI_GenConfig, on_text=None) -> tuple[str, Generation]:
        """Generate (blocking). `on_text(piece)` receives text as it completes; returns the text and counters."""
        stats = Generation()
        detokenize = self.pipeline.detokenizer()
        pieces = []
        for token in self.pipeline.generate(prepared, self.sampler(config), config.max_tokens,
                                            self._cancel.is_set, stats):
            piece = detokenize(token)
            if piece:
                pieces.append(piece)
                if on_text is not None:
                    on_text(piece)
        return "".join(pieces), stats

    def _metrics(self, config: OVGenAI_GenConfig, stats: Generation) -> dict[str, Any]:
        return {"load_time (s)": round(self._load_time_s, 2), **self.pipeline.metrics(stats),
                "stream": bool(config.stream)}

    def generate_type(self, config: OVGenAI_GenConfig) -> AsyncIterator[str | dict[str, Any]]:
        return self.generate_stream(config) if config.stream else self.generate_text(config)

    async def generate_text(self, config: OVGenAI_GenConfig) -> AsyncIterator[str | dict[str, Any]]:
        """Yields the metrics, then the whole text."""
        prepared = await asyncio.to_thread(self.prepare, config)
        self._begin(config)
        try:
            text, stats = await asyncio.to_thread(self._run, prepared, config)
        finally:
            self._end()
        logger.info(f"[{self.load_config.model_name}] {stats.new_tokens} tokens ({stats.finish_reason})")
        yield self._metrics(config, stats)
        yield text

    async def generate_stream(self, config: OVGenAI_GenConfig) -> AsyncIterator[str | dict[str, Any]]:
        """Yields text as it is generated, then the metrics."""
        prepared = await asyncio.to_thread(self.prepare, config)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()

        def send(piece: str) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, piece)

        def worker():
            outcome: Generation | Exception = RuntimeError("Unlimited-SVG generation ended without a result")
            try:
                _, outcome = self._run(prepared, config, send)
            except Exception as exc:  # noqa: BLE001 - raised to the consumer below
                outcome = exc
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, _Finished(outcome))

        self._begin(config)
        thread = threading.Thread(target=worker, name="unlimited-svg-generate", daemon=True)
        thread.start()
        try:
            while True:
                item = await queue.get()
                if isinstance(item, _Finished):
                    break
                yield item
        finally:
            # a consumer that stops early (client gone) stops the generation too
            self._cancel.set()
            await asyncio.to_thread(thread.join)
            self._end()
        if isinstance(item.outcome, Exception):
            raise item.outcome
        yield self._metrics(config, item.outcome)

    def _begin(self, config: OVGenAI_GenConfig) -> None:
        self._cancel.clear()
        self._active_request_id = config.request_id

    def _end(self) -> None:
        self._active_request_id = None

    async def cancel(self, request_id: str) -> bool:
        """Stop the running generation if it is `request_id`'s."""
        if request_id and request_id == self._active_request_id:
            self._cancel.set()
            logger.info(f"[{self.load_config.model_name}] cancelled {request_id}")
            return True
        return False

    async def unload_model(self, registry: ModelRegistry, model_name: str) -> bool:
        removed = await registry.register_unload(model_name)
        self.pipeline = None
        gc.collect()
        logger.info(f"[{model_name}] Unlimited-SVG unloaded")
        return removed
