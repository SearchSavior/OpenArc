"""Generation for optimum-intel VLM exports on plain OpenVINO (no OpenVINO GenAI, no transformers).

``VLMPipeline`` composes three independent parts:

0. ``architecture`` (``architecture.detect``): what the export is, identified from its graphs. Its
   ``ModelDescription`` names the parts below.
1. ``preprocessor`` (CPU, ``preprocess``): chat template, tokenizer and media -> ``PreparedPrompt`` (token ids,
   positions, vision jobs).
2. ``embedder`` (device, ``embedder.PromptEmbedder``): runs the jobs' tensors through the vision IRs and the token
   embedding IRs, and writes the rows where the prepared prompt says.
3. ``language_model`` (device, ``paged.PagedLanguageModel``): the paged-attention language model, prefilled in chunks
   and decoded one token at a time with the ``Sampler``.

One sequence runs at a time. Calls are not thread-safe; the OpenArc worker serializes them.
"""

from __future__ import annotations

import contextlib
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Mapping, Optional, Sequence

import numpy as np
import openvino as ov

from src.engine.openvino.vlm.architecture import Architecture, UnsupportedModelError, identify, read_signature
from src.engine.openvino.vlm.embedder import EmbeddedPrompt, PromptEmbedder
from src.engine.openvino.vlm.ir import ir_path
from src.engine.openvino.vlm.kv_cache import DeviceMemory, derive_max_model_len, generation_limit, resolve_max_model_len
from src.engine.openvino.vlm.paged import PagedLanguageModel
from src.engine.openvino.vlm.preprocess.base import Preprocessor, read_json
from src.engine.openvino.vlm.preprocess.prepared import PreparedPrompt
from src.engine.openvino.vlm.sampler import GenerationConfig, Sampler

logger = logging.getLogger(__name__)


@dataclass
class PerfMetrics:
    num_input_tokens: int = 0
    num_generated_tokens: int = 0
    preprocess_s: float = 0.0
    embed_s: float = 0.0
    ttft_s: float = 0.0
    generate_s: float = 0.0
    decode_step_s: List[float] = field(default_factory=list)

    @property
    def tpot_ms(self) -> float:
        return 1000.0 * float(np.mean(self.decode_step_s)) if self.decode_step_s else 0.0

    @property
    def throughput(self) -> float:
        decode = sum(self.decode_step_s)
        return len(self.decode_step_s) / decode if decode > 0 else 0.0

    @property
    def prefill_throughput(self) -> float:
        prefill = self.ttft_s - self.embed_s
        return self.num_input_tokens / prefill if prefill > 0 else 0.0


@dataclass
class GenerationResult:
    token_ids: List[int]
    finish_reason: str  # "stop" | "length" | "cancelled"
    metrics: PerfMetrics


class GenerationCancelled(Exception):
    pass


class VLMPipeline:
    """A loaded VLM: preprocessor + embedder + paged language model.

    :param model_dir: optimum-intel export (``openvino_*_model.xml`` + ``config.json``, ``tokenizer.json`` and the
        processor configs).
    :param device: OpenVINO device for every IR.
    :param properties: Compile properties for every IR (``INFERENCE_PRECISION_HINT``, ``KV_CACHE_PRECISION``,
        ``CACHE_DIR``...).
    :param prefill_chunk: Prompt tokens per prefill step; ``None`` prefills the whole prompt at once.
    :param max_model_len: Prompt + generated tokens of one request (vLLM's ``max_model_len``): the model's own limit
        by default, an int or ``"32k"``, or ``"auto"`` for the model's limit capped by free memory. The cache for it
        is reserved here, once (``kv_cache``).
    :param memory: What the device can give the cache (tests pass their own; measured after compilation otherwise).
    :param architecture: Load the export as this architecture instead of identifying it (its description must still
        match the graphs).
    """

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "CPU",
        properties: Optional[Mapping[str, Any]] = None,
        prefill_chunk: Optional[int] = None,
        max_model_len: int | str | None = None,
        core: Optional[ov.Core] = None,
        preprocessor: Optional[Preprocessor] = None,
        memory: Optional[Callable[[], DeviceMemory]] = None,
        architecture: Optional[Architecture] = None,
    ):
        self.model_dir = Path(model_dir)
        self.device = device
        self.properties = dict(properties or {})
        self.prefill_chunk = prefill_chunk
        self.core = core or ov.Core()
        self.config = read_json(self.model_dir / "config.json")
        language = self.core.read_model(ir_path(self.model_dir, "language"))
        signature = read_signature(self.model_dir, self.core, language)
        if architecture is None:
            architecture = identify(signature)
        elif not architecture.description.matches(signature):
            raise UnsupportedModelError(f"This export is not {architecture.name}: {', '.join(architecture.description.differences(signature))}")
        logger.info("%s: %s", architecture.name, signature)
        self.architecture = architecture
        self.signature = signature
        self.preprocessor = preprocessor or architecture.preprocessor(self.model_dir)
        self.tokenizer = self.preprocessor.tokenizer
        self.model_max_len = derive_max_model_len(self.config)
        requested_len, fit_to_memory = resolve_max_model_len(max_model_len, self.model_max_len)
        # The embedder compiles first, so the cache reservation sees the memory its IRs take.
        self.embedder = PromptEmbedder(self.model_dir, self.core, architecture, signature.lm_inputs, device, self.properties)
        self.language_model = PagedLanguageModel(
            language,
            self.core,
            architecture,
            device,
            self.properties,
            max_model_len=requested_len,
            fit_to_memory=fit_to_memory,
            memory=memory,
        )
        self.max_model_len = self.language_model.max_model_len
        self.default_generation_config = GenerationConfig.from_model_dir(self.model_dir)
        self._cancel = threading.Event()
        self._finish_reason = "length"

    # ------------------------------------------------------------------------------------------ CPU side
    def prepare(
        self,
        messages: Sequence[Dict[str, Any]],
        images: Sequence[Any] = (),
        videos: Sequence[Any] = (),
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        **template_kwargs: Any,
    ) -> PreparedPrompt:
        """Chat messages (content items ``{"type": "image"|"video"|"text"}``) and their media -> prepared prompt."""
        return self.preprocessor(messages, images=images, videos=videos, tools=tools, **template_kwargs)

    def prepare_text(self, text: str, images: Sequence[Any] = (), videos: Sequence[Any] = ()) -> PreparedPrompt:
        """An already rendered prompt; its control tokens are taken as written."""
        return self.preprocessor.prepare(text, images, videos)

    def prepare_ids(self, input_ids: Any) -> PreparedPrompt:
        return self.preprocessor.from_ids(input_ids)

    def generation_limit(self, prepared: PreparedPrompt, config: Optional[GenerationConfig] = None) -> int:
        """Tokens the request may generate (``ContextLengthError`` when its prompt leaves no room)."""
        config = config or self.default_generation_config
        return generation_limit(len(prepared.input_ids), config.max_new_tokens, self.max_model_len)

    def generation_config(self, **overrides: Any) -> GenerationConfig:
        base = self.default_generation_config
        merged = GenerationConfig(**{**vars(base), "stop_token_ids": set(base.stop_token_ids)})
        for key, value in overrides.items():
            if value is None:
                continue
            if key == "stop_token_ids":
                merged.stop_token_ids = set(merged.stop_token_ids) | set(value)
            else:
                setattr(merged, key, value)
        return merged

    # ------------------------------------------------------------------------------------------ device side
    def cancel(self) -> None:
        """Stop the running ``generate`` / ``stream`` at the next step."""
        self._cancel.set()

    def embed(self, prepared: PreparedPrompt) -> EmbeddedPrompt:
        return self.embedder.embed(prepared)

    def prefill(self, prompt: EmbeddedPrompt) -> Optional[np.ndarray]:
        """Prefill the prompt in steps of about ``prefill_chunk`` tokens (never cutting a span the model attends to
        whole); returns the last logits, ``None`` when cancelled."""
        total = len(prompt)
        chunk = self.prefill_chunk or total
        logits = None
        begin = 0
        while begin < total:
            if self._cancel.is_set():
                return None
            end = prompt.chunk_end(begin, chunk)
            logits = self.language_model.forward(prompt.step(begin, end), past_len=begin)
            begin = end
        return logits

    def stream(self, prepared: PreparedPrompt, config: Optional[GenerationConfig] = None, metrics: Optional[PerfMetrics] = None) -> Iterator[int]:
        """Yield generated token ids, at most ``generation_limit``; ``metrics`` (if given) is filled as generation
        proceeds."""
        config = config or self.default_generation_config
        metrics = metrics if metrics is not None else PerfMetrics()
        limit = self.generation_limit(prepared, config)
        self._cancel.clear()
        self._finish_reason = "length"
        start = time.perf_counter()
        prompt = self.embedder.embed(prepared)
        metrics.embed_s = time.perf_counter() - start
        metrics.num_input_tokens = len(prompt)
        sampler = Sampler(config, prepared.input_ids, prepared.suppressed_token_ids)
        logits = self.prefill(prompt)
        if logits is None:
            self._finish_reason = "cancelled"
            return
        past = len(prompt)
        token = sampler.sample(logits[-1])
        metrics.ttft_s = time.perf_counter() - start
        for index in range(limit):
            if sampler.is_stop(token):
                self._finish_reason = "stop"
                return
            metrics.num_generated_tokens += 1
            yield token
            if index + 1 >= limit:
                break
            if self._cancel.is_set():
                self._finish_reason = "cancelled"
                return
            step_start = time.perf_counter()
            logits = self.language_model.forward(self.embedder.decode_step(prompt, np.array([token]), past), past_len=past)
            past += 1
            token = sampler.sample(logits[-1])
            metrics.decode_step_s.append(time.perf_counter() - step_start)
        self._finish_reason = "length"
        metrics.generate_s = time.perf_counter() - start

    def generate(
        self,
        prepared: PreparedPrompt,
        config: Optional[GenerationConfig] = None,
        on_token: Optional[Callable[[int], Optional[bool]]] = None,
    ) -> GenerationResult:
        """Generate to completion. ``on_token`` returning ``True`` stops generation early."""
        metrics = PerfMetrics()
        tokens: List[int] = []
        start = time.perf_counter()
        finish = None
        with contextlib.closing(self.stream(prepared, config, metrics)) as stream:
            for token in stream:
                tokens.append(token)
                if on_token is not None and on_token(token):
                    finish = "stop"
                    break
        metrics.generate_s = time.perf_counter() - start
        return GenerationResult(tokens, finish or self._finish_reason, metrics)

    def release(self) -> None:
        self.language_model.release()
        self.embedder.release()
