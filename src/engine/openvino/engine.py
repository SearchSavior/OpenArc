"""OpenArc engine for vision-language models on the genai-free OpenVINO runtime.

Same surface as ``src.engine.ov_genai.vlm.OVGenAI_VLM`` (``load_model`` / ``generate_type`` / ``generate_text`` /
``generate_stream`` / ``cancel`` / ``unload_model``) so the worker registry treats both alike, but:

* inputs: chat messages are rendered with the model's own chat template and preprocessed on CPU by the
  model's ``Preprocessor`` (no transformers); ``input_ids`` requests are taken as-is;
* outputs: generated ids are cut into OpenAI buckets by the model's ``OutputParser``, on the ids of its
  ``Vocab`` enum and before any detokenization; only the text inside a bucket is decoded. Streaming
  yields ``{"chat_delta": [...]}`` items (``reasoning_content`` / ``content`` / ``tool_calls`` deltas); a
  non-streaming request yields ``{"message": {...}, "finish_reason": ...}``. Both end with the metrics dict.
  ``tool_call_parser`` is not used: the format is known from the model's ``ArcModelDesc``, which the registered ``model_type`` selects.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import logging
import threading
import time
from io import BytesIO
from typing import Any, AsyncIterator, Dict, List, Optional, Sequence, Tuple

from PIL import Image

from src.engine.openvino.errors import VisionInputError
from src.engine.openvino.model_desc import ArcModelDesc
from src.engine.openvino.pipeline import PerfMetrics, VLMPipeline
from src.engine.openvino.postprocess.parser import OutputFormat, OutputParser
from src.engine.openvino.preprocess.media import Video
from src.engine.openvino.preprocess.prepared import PreparedPrompt
from src.engine.openvino.sampler import GenerationConfig
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig
from src.server.schemas.registration import ModelLoadConfig
from src.server.utils.chat import flatten_message_content, normalize_tool_calls_for_template
from src.server.utils.structured_output import ResponseFormatError, structured_output_kwargs

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------------------------ message parsing
def _decode_data_url(url: Any, kind: str) -> Image.Image:
    if not isinstance(url, str) or not url.startswith("data:image/") or "," not in url:
        raise VisionInputError(f"{kind} must be a base64 data:image/... URL")
    try:
        return Image.open(BytesIO(base64.b64decode(url.split(",", 1)[1]))).convert("RGB")
    except Exception as exc:  # noqa: BLE001 - any decode failure is a bad request
        raise VisionInputError(f"Could not decode {kind}: {exc}") from exc


def _image_url(item: Dict[str, Any]) -> Any:
    value = item.get("image_url")
    return value.get("url") if isinstance(value, dict) else value


def parse_messages(messages: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Image.Image], List[Video]]:
    """Split OpenAI-style messages into Hugging Face chat-template messages and the media they reference.

    Content items:

    * ``{"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}``
    * ``{"type": "video", "video": ["data:image/...;base64,...", ...], "fps": 2.0, "frames_indices": [...]}`` - a
      video given as its already sampled frames. ``fps`` (of the source video) and ``frames_indices`` (the frames'
      positions in it) are optional and give the timestamps models print; without them frames are consecutive at
      24 fps, as in Hugging Face;
    * ``{"type": "text", "text": ...}``.

    Media items become ``{"type": "image"}`` / ``{"type": "video"}`` in order, so the model's chat template places
    its own placeholders; the preprocessor expands them.
    """
    rendered: List[Dict[str, Any]] = []
    images: List[Image.Image] = []
    videos: List[Video] = []
    for message in messages:
        content = message.get("content")
        item_out: Dict[str, Any] = {**message}
        if "tool_calls" in item_out:
            item_out["tool_calls"] = normalize_tool_calls_for_template(item_out["tool_calls"])
        if isinstance(content, list) and any(isinstance(c, dict) and c.get("type") in ("image_url", "video") for c in content):
            parts: List[Dict[str, Any]] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                kind = item.get("type")
                if kind == "image_url":
                    images.append(_decode_data_url(_image_url(item), "image_url"))
                    parts.append({"type": "image"})
                elif kind == "video":
                    frames = item.get("video")
                    if not isinstance(frames, list) or not frames:
                        raise VisionInputError("video must be a non-empty list of base64 data:image/... frames")
                    decoded = [_decode_data_url(f.get("url") if isinstance(f, dict) else f, "video frame") for f in frames]
                    videos.append(Video.of(decoded, {"fps": item.get("fps"), "frames_indices": item.get("frames_indices")}))
                    parts.append({"type": "video"})
                elif kind == "text":
                    parts.append({"type": "text", "text": item.get("text", "")})
            item_out["content"] = parts
        else:
            item_out["content"] = flatten_message_content(content)
        rendered.append(item_out)
    return rendered, images, videos


# ------------------------------------------------------------------------------------------------ engine
class OV_VLM:
    def __init__(self, load_config: ModelLoadConfig):
        self.load_config = load_config
        self.pipeline: Optional[VLMPipeline] = None
        self.output_format: Optional[OutputFormat] = None
        self._lock = threading.Lock()
        self._active_request_id: Optional[str] = None
        self.load_time_s = 0.0

    # ---------------------------------------------------------------------------------------- lifecycle
    def load_model(self, loader: ModelLoadConfig) -> None:
        if loader.draft_model_path:
            logger.warning(f"[{loader.model_name}] speculative decoding is not supported by the openvino VLM engine; ignoring draft model")
        if loader.tool_call_parser:
            logger.info(f"[{loader.model_name}] tool_call_parser is ignored: the openvino VLM engine parses the model's own format")
        properties = dict(loader.runtime_config or {})
        if loader.cache_dir:
            properties["CACHE_DIR"] = loader.cache_dir
        scheduler = loader.scheduler_config
        # max_num_batched_tokens bounds one prefill step. The cache is sized by max_model_len, once, at load.
        prefill_chunk = getattr(scheduler, "max_num_batched_tokens", None) if scheduler is not None else None
        unsupported = ("cache_size", "num_kv_blocks", "enable_prefix_caching", "use_cache_eviction", "use_sparse_attention", "num_linear_attention_blocks", "max_num_seqs")
        for knob in unsupported:
            if scheduler is not None and getattr(scheduler, knob, None):
                logger.warning(f"[{loader.model_name}] scheduler_config.{knob} is not supported by the openvino VLM engine; ignoring it (the cache is sized by max_model_len)")
        logger.info(f"[{loader.model_name}] loading openvino VLM on {loader.device} with {properties}")
        desc = ArcModelDesc.of(loader.model_type)
        start = time.perf_counter()
        self.pipeline = VLMPipeline(
            loader.model_path,
            desc,
            loader.device,
            properties,
            prefill_chunk=prefill_chunk,
            max_model_len=loader.max_model_len,
        )
        self.output_format = OutputFormat(self.pipeline.tokenizer, desc.vocab, desc.parser)
        self.load_time_s = time.perf_counter() - start
        logger.info(f"[{loader.model_name}] loaded ({desc.model_type.value}: {desc.name}, max_model_len={self.pipeline.max_model_len})")

    async def unload_model(self, registry, model_name: str) -> bool:
        removed = await registry.register_unload(model_name)
        if self.pipeline is not None:
            self.pipeline.release()
            self.pipeline = None
        self.output_format = None
        gc.collect()
        logger.info(f"[{self.load_config.model_name}] unloaded successfully")
        return removed

    # ---------------------------------------------------------------------------------------- inputs
    def prepare_inputs(self, gen_config: OVGenAI_GenConfig) -> PreparedPrompt:
        if gen_config.input_ids:
            return self.pipeline.prepare_ids(gen_config.input_ids)
        if gen_config.prompt:
            return self.pipeline.prepare_text(gen_config.prompt)
        messages, images, videos = parse_messages(gen_config.messages or [])
        return self.pipeline.prepare(messages, images=images, videos=videos, tools=gen_config.tools, **(gen_config.chat_template_kwargs or {}))

    def output_parser(self, gen_config: OVGenAI_GenConfig, prepared: PreparedPrompt) -> OutputParser:
        return self.output_format.parser(gen_config.tools, prepared.input_ids)

    def create_generation_config(self, config: OVGenAI_GenConfig) -> GenerationConfig:
        if structured_output_kwargs(config.response_format) is not None:
            raise ResponseFormatError("response_format json_object/json_schema is not supported by the openvino VLM engine yet")
        overrides: Dict[str, Any] = {
            # Unset: everything max_model_len leaves after the prompt (vLLM); the contract's default is not a request.
            "max_new_tokens": config.max_tokens if "max_tokens" in config.model_fields_set else None,
            "temperature": config.temperature,
            "top_k": config.top_k,
            "top_p": config.top_p,
            "repetition_penalty": config.repetition_penalty,
            "frequency_penalty": config.frequency_penalty or None,
            "presence_penalty": config.presence_penalty or None,
            "rng_seed": config.seed or None,
            # The format's turn-ending ids, by id: added to generation_config.json's stops.
            "stop_token_ids": self.output_format.stop_token_ids,
        }
        generation = self.pipeline.generation_config(**overrides)
        # OpenAI semantics: temperature 0 is greedy.
        if config.temperature is not None and config.temperature <= 0:
            generation.do_sample = False
        return generation

    # ---------------------------------------------------------------------------------------- generation
    def generate_type(self, gen_config: OVGenAI_GenConfig):
        return self.generate_stream(gen_config) if gen_config.stream else self.generate_text(gen_config)

    def _run(self, prepared: PreparedPrompt, config: GenerationConfig, parser: OutputParser, emit=None) -> Tuple[PerfMetrics, str]:
        """Blocking generation; feeds every token to ``parser`` and hands non-empty delta lists to ``emit``."""
        with self._lock:

            def on_token(token: int) -> bool:
                deltas = parser.feed([token])
                if deltas and emit is not None:
                    emit(deltas)
                return False

            result = self.pipeline.generate(prepared, config, on_token=on_token)
            deltas = parser.finish(stopped=result.finish_reason == "stop")
            if deltas and emit is not None:
                emit(deltas)
            return result.metrics, result.finish_reason

    async def generate_text(self, gen_config: OVGenAI_GenConfig) -> AsyncIterator[Dict[str, Any]]:
        config = self.create_generation_config(gen_config)
        prepared = await asyncio.to_thread(self.prepare_inputs, gen_config)
        self.pipeline.generation_limit(prepared, config)  # refuse a prompt that does not fit before anything runs
        parser = self.output_parser(gen_config, prepared)
        self._active_request_id = gen_config.request_id
        try:
            metrics, finish = await asyncio.to_thread(self._run, prepared, config, parser)
        finally:
            self._active_request_id = None
        finish_reason = parser.finish_reason if finish == "stop" else finish
        logger.info(f"[{self.load_config.model_name}] Generation completed ({metrics.num_generated_tokens} tokens, {finish_reason})")
        yield self.collect_metrics(gen_config, metrics)
        yield {"message": parser.message(), "finish_reason": finish_reason}

    async def generate_stream(self, gen_config: OVGenAI_GenConfig) -> AsyncIterator[Dict[str, Any]]:
        config = self.create_generation_config(gen_config)
        prepared = await asyncio.to_thread(self.prepare_inputs, gen_config)
        self.pipeline.generation_limit(prepared, config)
        parser = self.output_parser(gen_config, prepared)
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        done = object()

        def emit(deltas: List[Dict[str, Any]]) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, {"chat_delta": deltas})

        async def run():
            try:
                return await asyncio.to_thread(self._run, prepared, config, parser, emit)
            finally:
                loop.call_soon_threadsafe(queue.put_nowait, done)

        self._active_request_id = gen_config.request_id
        task = asyncio.create_task(run())
        try:
            while True:
                item = await queue.get()
                if item is done:
                    break
                yield item
            metrics, _ = await task
        finally:
            self._active_request_id = None
            if not task.done():
                self.pipeline.cancel()
        yield self.collect_metrics(gen_config, metrics)

    async def cancel(self, request_id: str) -> bool:
        if self._active_request_id == request_id and self.pipeline is not None:
            self.pipeline.cancel()
            logger.info(f"[{self.load_config.model_name}] Cancellation triggered for request {request_id}")
            return True
        return False

    def collect_metrics(self, gen_config: OVGenAI_GenConfig, metrics: PerfMetrics) -> Dict[str, Any]:
        out: Dict[str, Any] = {
            "load_time (s)": round(self.load_time_s, 2),
            "ttft (s)": round(metrics.ttft_s, 2),
            "tpot (ms)": round(metrics.tpot_ms, 5),
            "prefill_throughput (tokens/s)": round(metrics.prefill_throughput, 5),
            "decode_throughput (tokens/s)": round(metrics.throughput, 5),
            "decode_duration (s)": round(metrics.generate_s, 5),
            "input_token": metrics.num_input_tokens,
            "new_input_tokens": metrics.num_input_tokens,
            "prefix_cache_hit_tokens": 0,
            "new_token": metrics.num_generated_tokens,
            "total_token": metrics.num_input_tokens + metrics.num_generated_tokens,
            "stream": gen_config.stream,
        }
        if gen_config.stream and hasattr(gen_config, "stream_chunk_tokens"):
            out["stream_chunk_tokens"] = gen_config.stream_chunk_tokens
        return out
