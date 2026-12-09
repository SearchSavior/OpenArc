"""OpenArc engine for Qwen4-MoE (model_type qwen4_moe) on the pure-OpenVINO pipeline of this package.

Serves the same contract as the OpenVINO GenAI VLM engine (OpenAI messages in; text, streaming, tool calls and
metrics out) without OpenVINO GenAI: the models are built from the Hugging Face checkpoint with the OpenVINO Python
API, the language model runs on the paged runtime, and every input is preprocessed in Python.

Load it with ``engine: openvino`` and ``model_type: vlm`` (an ``ovgenai`` VLM load of a qwen4_moe Hugging Face
checkpoint is routed here as well, since VLMPipeline cannot read a checkpoint). ``model_path`` is the checkpoint
folder. ``runtime_config`` is passed to ``compile_model``; ``cache_dir`` caches the built IR and the compiled blobs;
``scheduler_config`` maps ``max_num_batched_tokens`` (prefill chunk), ``enable_prefix_caching``, ``num_kv_blocks``
and ``cache_size`` (GB) onto the paged runtime. ``runtime_config`` keys ``WEIGHT_FORMAT`` (int8 | int4),
``WEIGHT_GROUP_SIZE``, ``WEIGHT_RATIO`` and ``WEIGHT_SYM`` request NNCF weight compression of the build, as
``optimum-cli export openvino --weight-format`` applies it; they are not passed to the plugin.

Accepted user content items, next to {"type": "text"}:
  {"type": "image_url", "image_url": {"url": "data:image/...;base64,..."}}
  {"type": "video_url", "video_url": {"url": "data:video/...;base64,...", "fps": 30}}   (decoded with PyAV or OpenCV)
  {"type": "video", "video": ["data:image/...;base64,...", ...], "fps": 2}             (frames already decoded)
"fps" is the source frame rate and is optional; for an encoded video the container's rate is used.
"""

from __future__ import annotations

import asyncio
import base64
import gc
import json
import logging
import tempfile
import threading
import time
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from types import SimpleNamespace
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple, Union

import numpy as np
from PIL import Image

from src.engine.openvino.qwen4_moe.pipeline import GenerationConfig, Qwen4MoePipeline
from src.engine.openvino.qwen4_moe.processing import IMAGE_TAG, VIDEO_TAG, VisionItem
from src.engine.vision import VisionInputError
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig
from src.server.schemas.registration import ModelLoadConfig
from src.server.utils.chat import flatten_message_content, flatten_messages

logger = logging.getLogger(__name__)


def is_qwen4_moe_checkpoint(model_path: str) -> bool:
    """A Hugging Face qwen4_moe checkpoint folder: config.json model_type qwen4_moe and safetensors weights."""
    path = Path(model_path)
    try:
        config = json.loads((path / "config.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return False
    return isinstance(config, dict) and config.get("model_type") == "qwen4_moe" and any(path.glob("*.safetensors"))


# ------------------------------------------------------------------------------------------------ media decoding
def _data_url_bytes(url: Any, kind: str) -> bytes:
    if not isinstance(url, str) or not url.startswith("data:"):
        shown = url[:64] if isinstance(url, str) else type(url).__name__
        raise VisionInputError(f"{kind} must be a base64 data URL (data:...;base64,...), got {shown!r}")
    header, _, payload = url.partition(",")
    if not payload or ";base64" not in header:
        raise VisionInputError(f"{kind} data URL is not base64 encoded")
    return base64.b64decode(payload)


def _decode_image(url: Any) -> Image.Image:
    return Image.open(BytesIO(_data_url_bytes(url, "image_url"))).convert("RGB")


def decode_video(data: bytes) -> Tuple[np.ndarray, Optional[float]]:
    """Decode an encoded video to [frames, height, width, 3] uint8 RGB and its frame rate (None if unknown)."""
    try:
        import av  # type: ignore[import-not-found]
    except ImportError:
        av = None
    if av is not None:
        with av.open(BytesIO(data)) as container:
            stream = container.streams.video[0]
            rate = stream.average_rate or stream.base_rate
            frames = [frame.to_ndarray(format="rgb24") for frame in container.decode(stream)]
        fps = float(rate) if rate else None
    else:
        try:
            import cv2  # type: ignore[import-not-found]
        except ImportError as exc:
            raise VisionInputError("Decoding video_url needs PyAV (pip install av) or OpenCV (pip install opencv-python)") from exc
        with tempfile.NamedTemporaryFile(suffix=".video") as handle:
            handle.write(data)
            handle.flush()
            capture = cv2.VideoCapture(handle.name)
            try:
                fps = capture.get(cv2.CAP_PROP_FPS) or None
                frames = []
                while True:
                    ok, frame = capture.read()
                    if not ok:
                        break
                    frames.append(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            finally:
                capture.release()
    if not frames:
        raise VisionInputError("video_url has no decodable frames")
    return np.stack(frames), fps


def _optional_fps(value: Any) -> Optional[float]:
    if value is None:
        return None
    fps = float(value)
    if fps <= 0:
        raise VisionInputError(f"fps must be positive, got {value}")
    return fps


@dataclass
class _RawVision:
    images: List[Image.Image] = field(default_factory=list)
    videos: List[np.ndarray] = field(default_factory=list)
    video_fps: List[Optional[float]] = field(default_factory=list)


@dataclass
class PreparedRequest:
    prompt: str
    images: List[VisionItem] = field(default_factory=list)
    videos: List[VisionItem] = field(default_factory=list)
    preprocess_ms: float = 0.0


# ------------------------------------------------------------------------------------------------ streaming
class TokenizerAdapter:
    """The decode/encode surface OpenArc's token-ID tool streamers use, over a Hugging Face tokenizer."""

    def __init__(self, tokenizer: Any):
        self.tokenizer = tokenizer

    def decode(self, ids: Any, skip_special_tokens: bool = True) -> str:
        return self.tokenizer.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

    def encode(self, text: str, add_special_tokens: bool = False) -> Any:
        ids = self.tokenizer(text, add_special_tokens=add_special_tokens)["input_ids"]
        return SimpleNamespace(input_ids=SimpleNamespace(data=np.asarray([ids], dtype=np.int64)))


class TextStreamer:
    """Token ids in, decoded text chunks out on ``text_queue`` (None ends the stream).

    Every ``stream_chunk_tokens`` tokens the cumulative decode is diffed against what was sent, holding back an
    incomplete UTF-8 sequence. Thread-safe towards the event loop that created it.
    """

    def __init__(self, tokenizer: Any, chunk_tokens: int = 1):
        self.tokenizer = tokenizer
        self.chunk_tokens = max(1, int(chunk_tokens or 1))
        self.tokens: List[int] = []
        self.pending = 0
        self.sent = 0
        self.text_queue: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
        self._cancelled = threading.Event()
        try:
            self._loop = asyncio.get_running_loop()
        except RuntimeError:
            self._loop = None

    def _enqueue(self, item: Optional[str]) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(self.text_queue.put_nowait, item)
        else:
            self.text_queue.put_nowait(item)

    def write(self, token: Union[int, List[int]]) -> bool:
        if self._cancelled.is_set():
            return True
        ids = token if isinstance(token, list) else [token]
        self.tokens.extend(int(t) for t in ids)
        self.pending += len(ids)
        if self.pending >= self.chunk_tokens:
            text = self.tokenizer.decode(self.tokens, skip_special_tokens=True)
            chunk = text[self.sent :]
            if chunk and chr(65533) not in chunk:
                self._enqueue(chunk)
                self.sent = len(text)
                self.pending = 0
        return False

    def end(self) -> None:
        text = self.tokenizer.decode(self.tokens, skip_special_tokens=True)
        if len(text) > self.sent:
            self._enqueue(text[self.sent :])
        self._enqueue(None)

    def cancel(self) -> None:
        self._cancelled.set()

    def is_cancelled(self) -> bool:
        return self._cancelled.is_set()


class _CancelFlag:
    """Streamer stand-in for non-streaming requests: only answers cancellation."""

    def __init__(self):
        self._cancelled = threading.Event()

    def write(self, token: Any) -> bool:
        return self._cancelled.is_set()

    def cancel(self) -> None:
        self._cancelled.set()


# ------------------------------------------------------------------------------------------------ engine
class OV_Qwen4MoeVLM:
    """Qwen4-MoE image/video/text chat on the pure-OpenVINO pipeline."""

    def __init__(self, load_config: ModelLoadConfig):
        self.load_config = load_config
        self.pipeline: Optional[Qwen4MoePipeline] = None
        self.tokenizer = None
        self._tokenizer_adapter: Optional[TokenizerAdapter] = None
        self._active_request_id: Optional[str] = None
        self._active_streamer: Any = None
        self._lock = threading.Lock()

    # ---------------------------------------------------------------- load / unload
    def load_model(self, loader: ModelLoadConfig) -> None:
        if not is_qwen4_moe_checkpoint(loader.model_path):
            raise ValueError(
                f"{loader.model_path} is not a qwen4_moe Hugging Face checkpoint (config.json model_type qwen4_moe "
                "and *.safetensors); the OpenVINO Qwen4-MoE engine builds its graphs from the checkpoint"
            )
        if loader.draft_model_path:
            logger.warning(f"[{loader.model_name}] draft_model_path is not used by the OpenVINO Qwen4-MoE engine")
        properties = dict(loader.runtime_config or {})
        # Engine options carried in runtime_config (not plugin properties): NNCF weight compression of the build.
        compression = {
            "weight_format": properties.pop("WEIGHT_FORMAT", None),
            "group_size": properties.pop("WEIGHT_GROUP_SIZE", None),
            "ratio": properties.pop("WEIGHT_RATIO", None),
            "sym": str(properties.pop("WEIGHT_SYM", False)).lower() in ("1", "true", "yes"),
        }
        if compression["group_size"] is not None:
            compression["group_size"] = int(compression["group_size"])
        if compression["ratio"] is not None:
            compression["ratio"] = float(compression["ratio"])
        if loader.cache_dir:
            properties.setdefault("CACHE_DIR", loader.cache_dir)
        scheduler = loader.scheduler_config.model_dump(exclude_unset=True) if loader.scheduler_config else {}
        kwargs: Dict[str, Any] = {}
        if scheduler.get("max_num_batched_tokens"):
            kwargs["max_num_batched_tokens"] = int(scheduler["max_num_batched_tokens"])
        if scheduler.get("enable_prefix_caching") is not None:
            kwargs["enable_prefix_caching"] = bool(scheduler["enable_prefix_caching"])
        if scheduler.get("cache_size"):
            kwargs["max_cache_bytes"] = int(scheduler["cache_size"]) * 1024**3
        if scheduler.get("num_kv_blocks"):
            kwargs["max_cache_blocks"] = int(scheduler["num_kv_blocks"])
        logger.info(f"{loader.model_name}: Qwen4-MoE OpenVINO pipeline on {loader.device} with {properties} {kwargs}")
        max_blocks = kwargs.pop("max_cache_blocks", None)
        self.pipeline = Qwen4MoePipeline(loader.model_path, loader.device, properties, **kwargs, **compression)
        if max_blocks:
            lm = self.pipeline.lm
            limit = max_blocks * lm.block_size
            lm.max_cache_tokens = limit if lm.max_cache_tokens is None else min(lm.max_cache_tokens, limit)
        self.tokenizer = self.pipeline.tokenizer
        self._tokenizer_adapter = TokenizerAdapter(self.tokenizer)
        logger.info(f"{loader.model_name} loaded successfully")

    async def unload_model(self, registry: Any, model_name: str) -> bool:
        removed = await registry.register_unload(model_name)
        if self.pipeline is not None:
            self.pipeline.release()
            self.pipeline = None
        self.tokenizer = None
        self._tokenizer_adapter = None
        gc.collect()
        logger.info(f"[{self.load_config.model_name}] unloaded successfully")
        return removed

    # ---------------------------------------------------------------- inputs
    def _collect_vision(self, messages: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], _RawVision]:
        """Decode the vision items of every message and put the native tag where each one was."""
        raw = _RawVision()
        text_messages: List[Dict[str, Any]] = []
        for message in messages:
            content = message.get("content", "")
            if not isinstance(content, list):
                text_messages.append({**message, "content": flatten_message_content(content)})
                continue
            parts: List[str] = []
            for item in content:
                if not isinstance(item, dict):
                    continue
                kind = item.get("type")
                if kind == "text":
                    parts.append(item.get("text", ""))
                elif kind == "image_url":
                    image_url = item.get("image_url", {})
                    raw.images.append(_decode_image(image_url.get("url") if isinstance(image_url, dict) else image_url))
                    parts.append(IMAGE_TAG)
                elif kind == "video_url":
                    video_url = item.get("video_url", {})
                    url = video_url.get("url") if isinstance(video_url, dict) else video_url
                    frames, container_fps = decode_video(_data_url_bytes(url, "video_url"))
                    fps = (video_url.get("fps") if isinstance(video_url, dict) else None) or item.get("fps")
                    raw.videos.append(frames)
                    raw.video_fps.append(_optional_fps(fps) or container_fps)
                    parts.append(VIDEO_TAG)
                elif kind == "video":
                    frames = item.get("video")
                    if not isinstance(frames, list) or not frames:
                        raise VisionInputError("A 'video' content item needs a non-empty list of frame data URLs")
                    raw.videos.append(np.stack([np.asarray(_decode_image(frame)) for frame in frames]))
                    raw.video_fps.append(_optional_fps(item.get("fps")))
                    parts.append(VIDEO_TAG)
            text_messages.append({**message, "content": flatten_message_content("".join(parts))})
        return text_messages, raw

    def prepare_inputs(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        chat_template_kwargs: Optional[dict] = None,
    ) -> PreparedRequest:
        """Chat template + Hugging Face image/video preprocessing. Failures here are client errors (HTTP 400)."""
        start = time.perf_counter()
        try:
            text_messages, raw = self._collect_vision(messages)
            images, videos = self.pipeline.preprocess(raw.images, raw.videos, raw.video_fps)
        except VisionInputError:
            raise
        except Exception as exc:
            raise VisionInputError(f"Could not decode or preprocess the request's images/videos: {exc}") from exc
        prompt: str = self.tokenizer.apply_chat_template(
            flatten_messages(text_messages),
            tokenize=False,
            tools=tools,
            add_generation_prompt=True,
            **(chat_template_kwargs or {}),
        )
        return PreparedRequest(prompt, images, videos, (time.perf_counter() - start) * 1000.0)

    def _strip_stray_vision_tokens(self, request: PreparedRequest) -> PreparedRequest:
        """Drop native tags when the request has no input of that kind (text that quotes a tag); more tags than
        inputs otherwise is a client error."""
        for tag, count in ((IMAGE_TAG, len(request.images)), (VIDEO_TAG, len(request.videos))):
            present = request.prompt.count(tag)
            if present <= count:
                continue
            if count:
                raise VisionInputError(f"The prompt has {present} {tag} tags for {count} input(s)")
            logger.warning(
                f"[{self.load_config.model_name}] prompt contains {present} {tag} tag(s) but no matching input; "
                "stripping them"
            )
            request.prompt = request.prompt.replace(tag, " ")
        return request

    def _resolve_request(self, gen_config: OVGenAI_GenConfig) -> PreparedRequest:
        if gen_config.input_ids:
            request = PreparedRequest(self.tokenizer.decode(gen_config.input_ids, skip_special_tokens=False))
        elif gen_config.prompt:
            request = PreparedRequest(gen_config.prompt)
        else:
            request = self.prepare_inputs(gen_config.messages, gen_config.tools, gen_config.chat_template_kwargs)
        return self._strip_stray_vision_tokens(request)

    def create_generation_config(self, config: OVGenAI_GenConfig) -> GenerationConfig:
        base = self.pipeline.generation_config
        generation = GenerationConfig(
            max_new_tokens=config.max_tokens,
            do_sample=base.do_sample if config.temperature > 0 else False,
            temperature=config.temperature,
            top_k=config.top_k,
            top_p=config.top_p,
            repetition_penalty=config.repetition_penalty,
            presence_penalty=config.presence_penalty or 0.0,
            frequency_penalty=config.frequency_penalty or 0.0,
            rng_seed=config.seed,
            stop_token_ids=set(base.stop_token_ids),
        )
        if config.response_format and config.response_format.get("type") not in (None, "text"):
            logger.warning(f"[{self.load_config.model_name}] response_format is not enforced by the OpenVINO Qwen4-MoE engine")
        return generation

    # ---------------------------------------------------------------- generation
    def _select_streamer(self, gen_config: OVGenAI_GenConfig) -> Any:
        """qwen35 tool requests stream parsed deltas through OpenArc's token-ID tool streamer; others stream text."""
        parser = getattr(gen_config, "tool_call_parser", None)
        if gen_config.tools and parser == "qwen35":
            from src.engine.ov_genai.tool_parse.qwen35 import Qwen35ToolCallStreamer

            return Qwen35ToolCallStreamer(self._tokenizer_adapter, gen_config)
        return TextStreamer(self.tokenizer, gen_config.stream_chunk_tokens)

    def _ensure_parser(self, gen_config: OVGenAI_GenConfig) -> None:
        if getattr(gen_config, "tool_call_parser", None) is None:
            parser = getattr(self.load_config, "tool_call_parser", None)
            if parser is not None:
                gen_config.tool_call_parser = parser.value

    def _run(self, request: PreparedRequest, generation: GenerationConfig, streamer: Any):
        with self._lock:
            return self.pipeline.generate(
                request.prompt,
                request.images,
                request.videos,
                generation,
                streamer=streamer,
                preprocess_ms=request.preprocess_ms,
            )

    def generate_type(self, gen_config: OVGenAI_GenConfig):
        return self.generate_stream(gen_config) if gen_config.stream else self.generate_text(gen_config)

    async def generate_text(self, gen_config: OVGenAI_GenConfig) -> AsyncIterator[Union[Dict[str, Any], str]]:
        """Non-streaming: yields metrics (dict), then the text."""
        self._ensure_parser(gen_config)
        generation = self.create_generation_config(gen_config)
        request = await asyncio.to_thread(self._resolve_request, gen_config)
        flag = _CancelFlag()
        self._active_request_id, self._active_streamer = gen_config.request_id, flag
        try:
            result = await asyncio.to_thread(self._run, request, generation, flag)
        finally:
            self._active_request_id = self._active_streamer = None
        logger.info(f"[{self.load_config.model_name}] Generation completed, generated {len(result.text)} characters")
        yield self.collect_metrics(gen_config, result.perf_metrics)
        yield result.text

    async def generate_stream(self, gen_config: OVGenAI_GenConfig) -> AsyncIterator[Union[str, Dict[str, Any]]]:
        """Streaming: yields text chunks (or {"chat_delta": [...]} for tool streams), then metrics."""
        self._ensure_parser(gen_config)
        generation = self.create_generation_config(gen_config)
        request = await asyncio.to_thread(self._resolve_request, gen_config)
        streamer = self._select_streamer(gen_config)
        self._active_request_id, self._active_streamer = gen_config.request_id, streamer

        async def run():
            try:
                return await asyncio.to_thread(self._run, request, generation, streamer)
            except Exception:
                # end() runs in the pipeline's finally; make sure the drain loop ends even if it did not.
                streamer.text_queue.put_nowait(None)
                raise

        task = asyncio.create_task(run())
        try:
            while True:
                chunk = await streamer.text_queue.get()
                if chunk is None:
                    break
                yield chunk
            result = await task
        finally:
            self._active_request_id = self._active_streamer = None
        yield self.collect_metrics(gen_config, result.perf_metrics)

    async def cancel(self, request_id: str) -> bool:
        if self._active_request_id == request_id and self._active_streamer is not None:
            self._active_streamer.cancel()
            logger.info(f"[{self.load_config.model_name}] Cancellation triggered for request {request_id}")
            return True
        return False

    def collect_metrics(self, gen_config: OVGenAI_GenConfig, perf) -> Dict[str, Any]:
        new_input = perf.num_input_tokens - perf.prefix_cache_hit_tokens
        ttft_s = (perf.preprocess_ms + perf.ttft_ms) / 1000
        metrics: Dict[str, Any] = {
            "load_time (s)": round(perf.load_time_ms / 1000, 2),
            # Time to first token including this engine's request preprocessing (decode, resize, patchify).
            "ttft (s)": round((perf.preprocess_ms + perf.ttft_ms) / 1000, 2),
            "tpot (ms)": round(perf.tpot_ms, 5),
            "prefill_throughput (tokens/s)": round(new_input / ttft_s, 2) if ttft_s > 0 else 0.0,
            "decode_throughput (tokens/s)": round(perf.throughput, 5),
            "decode_duration (s)": round(perf.generate_ms / 1000, 5),
            "input_token": perf.num_input_tokens,
            "new_input_tokens": new_input,
            "prefix_cache_hit_tokens": perf.prefix_cache_hit_tokens,
            "new_token": perf.num_generated_tokens,
            "total_token": perf.num_input_tokens + perf.num_generated_tokens,
            "preprocess (s)": round(perf.preprocess_ms / 1000, 4),
            "vision_encode (s)": round(perf.vision_ms / 1000, 4),
            "stream": gen_config.stream,
        }
        if gen_config.stream and hasattr(gen_config, "stream_chunk_tokens"):
            metrics["stream_chunk_tokens"] = gen_config.stream_chunk_tokens
        return metrics
