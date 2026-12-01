"""OpenArc's engine for Liquid AI's d1 decision models: the System One API on OpenVINO (`pipeline.D1Pipeline`)."""

from __future__ import annotations

import asyncio
import gc
import logging
import time
from typing import Any, Dict, List, Sequence, Union

from src.engine.openvino.d1.pipeline import D1Pipeline
from src.server.model_registry import ModelRegistry
from src.server.schemas.modeling.contract_d1 import OV_SystemOneConfig, SystemOneBatchRequest
from src.server.schemas.registration import ModelLoadConfig

logger = logging.getLogger(__name__)


class OVD1:
    """A d1 checkpoint exported with `src.engine.openvino.d1.export`, serving `system_one` calls."""

    def __init__(self, load_config: ModelLoadConfig):
        self.load_config = load_config
        self.pipeline: D1Pipeline | None = None

    def load_model(self, load_config: ModelLoadConfig) -> None:
        properties = dict(load_config.runtime_config or {})
        if load_config.cache_dir:
            properties["CACHE_DIR"] = load_config.cache_dir
        start = time.perf_counter()
        self.pipeline = D1Pipeline(load_config.model_path, load_config.device, properties)
        logger.info(f"[{load_config.model_name}] d1 loaded in {time.perf_counter() - start:.1f}s "
                    f"(audio: {self.pipeline.audio})")

    def serve(self, calls: Sequence[SystemOneBatchRequest]) -> List[Union[Dict[str, Any], ValueError]]:
        """Several calls (each a batch of requests) in shared passes. A call with a bad request (a question this
        model cannot answer, an unreadable media item) gets its ValueError and the others run."""
        start = time.perf_counter()
        prepared, errors = [], {}
        for c, call in enumerate(calls):
            options = OV_SystemOneConfig(**call.model_dump(include=set(OV_SystemOneConfig.model_fields)))
            try:
                prepared.append((c, [self.pipeline.prepare(r, options) for r in call.requests]))
            except ValueError as exc:
                errors[c] = exc
        flat = [req for _, reqs in prepared for req in reqs]
        results = iter(self.pipeline.run(flat) if flat else [])
        elapsed = time.perf_counter() - start
        out: List[Union[Dict[str, Any], ValueError]] = []
        own = dict(prepared)
        for c in range(len(calls)):
            if c in errors:
                out.append(errors[c])
                continue
            responses = [next(results) for _ in own[c]]
            out.append({"responses": responses,
                        "metrics": {"requests": len(responses), "calls_batched": len(prepared),
                                    "input_tokens": sum(r["usage"]["input_tokens"] for r in responses),
                                    "seconds": round(elapsed, 4)}})
        return out

    async def serve_async(self, calls: Sequence[SystemOneBatchRequest]) -> List[Union[Dict[str, Any], ValueError]]:
        return await asyncio.to_thread(self.serve, calls)

    async def unload_model(self, registry: ModelRegistry, model_name: str) -> bool:
        removed = await registry.register_unload(model_name)
        self.pipeline = None
        gc.collect()
        logger.info(f"[{model_name}] d1 unloaded")
        return removed
