"""Qwen4-MoE image/video/text generation in plain OpenVINO Python.

``Qwen4MoePipeline`` builds the models from the Hugging Face checkpoint (``graph.build_models``), compiles them,
runs the language model through the paged runtime (``runtime.PagedLanguageModel``) and does all input preprocessing
in Python (``processing.Qwen4MoeProcessor``). The generation loop follows the OpenVINO GenAI VLM pipeline for this
model: prompt embeddings with the vision features scattered over the pad tokens, n-gram embeddings of the prompt
from an EOS-filled history, M-RoPE prompt positions and ``rope_delta`` for decoding, and the GenAI sampler's logit
processing order (repetition / presence / frequency penalties, then top-k, temperature, top-p).
"""

from __future__ import annotations

import hashlib
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Set

import numpy as np
import openvino as ov

from .processing import Qwen4MoeProcessor, VisionItem
from .runtime import PagedLanguageModel, prepare_model_for_paged_attention
from .weights import ModelConfig

logger = logging.getLogger(__name__)

IR_FORMAT_VERSION = "1"
_MODEL_FILES = {
    "language": "openvino_language_model.xml",
    "text_embeddings": "openvino_text_embeddings_model.xml",
    "ngram_embeddings": "openvino_ngram_embeddings_model.xml",
    "vision_embeddings": "openvino_vision_embeddings_model.xml",
    "vision_embeddings_pos": "openvino_vision_embeddings_pos_model.xml",
    "vision_embeddings_merger": "openvino_vision_embeddings_merger_model.xml",
}


# ---------------------------------------------------------------------------------------------- configuration
@dataclass
class GenerationConfig:
    max_new_tokens: int = 1024
    do_sample: bool = False
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    rng_seed: Optional[int] = None
    stop_token_ids: Set[int] = field(default_factory=set)
    ignore_eos: bool = False
    min_new_tokens: int = 0

    @classmethod
    def from_model_dir(cls, model_dir: str | Path) -> "GenerationConfig":
        config = cls()
        path = Path(model_dir) / "generation_config.json"
        if not path.exists():
            return config
        raw = json.loads(path.read_text(encoding="utf-8"))
        config.do_sample = bool(raw.get("do_sample", False))
        for key in ("temperature", "top_p", "repetition_penalty"):
            if raw.get(key) is not None:
                setattr(config, key, float(raw[key]))
        if raw.get("top_k") is not None:
            config.top_k = int(raw["top_k"])
        eos = raw.get("eos_token_id")
        if eos is not None:
            config.stop_token_ids = set(eos if isinstance(eos, list) else [eos])
        return config


@dataclass
class PerfMetrics:
    load_time_ms: float = 0.0
    num_input_tokens: int = 0
    num_generated_tokens: int = 0
    prefix_cache_hit_tokens: int = 0
    preprocess_ms: float = 0.0
    vision_ms: float = 0.0
    ttft_ms: float = 0.0
    token_times_ms: List[float] = field(default_factory=list)
    generate_ms: float = 0.0

    @property
    def tpot_ms(self) -> float:
        return float(np.mean(self.token_times_ms)) if self.token_times_ms else 0.0

    @property
    def throughput(self) -> float:
        return 1000.0 / self.tpot_ms if self.tpot_ms > 0 else 0.0

    @property
    def prefill_throughput(self) -> float:
        new_tokens = self.num_input_tokens - self.prefix_cache_hit_tokens
        return new_tokens / (self.ttft_ms / 1000.0) if self.ttft_ms > 0 else 0.0


@dataclass
class GenerationResult:
    text: str
    token_ids: List[int]
    finish_reason: str
    perf_metrics: PerfMetrics


# ---------------------------------------------------------------------------------------------- sampler
class Sampler:
    """Greedy / multinomial sampling with the GenAI logit-processing order."""

    def __init__(self, config: GenerationConfig, prompt_ids: Sequence[int], vocab_size: int):
        self.config = config
        self.rng = np.random.default_rng(config.rng_seed)
        self.prompt_unique = np.unique(np.asarray(prompt_ids, dtype=np.int64)) if config.repetition_penalty != 1.0 else None
        self.counts: Dict[int, int] = {}
        self.vocab_size = vocab_size
        self.stop_ids = np.asarray(sorted(config.stop_token_ids), dtype=np.int64)

    @staticmethod
    def _penalize(logits: np.ndarray, ids: np.ndarray, amount: np.ndarray | float, multiplicative: bool) -> None:
        values = logits[ids]
        if multiplicative:
            logits[ids] = np.where(values >= 0, values / amount, values * amount)
        else:
            logits[ids] = np.where(values >= 0, values - amount, values + amount)

    def sample(self, logits: np.ndarray) -> int:
        c = self.config
        logits = np.array(logits, dtype=np.float32, copy=True)
        generated = len(self.counts) > 0
        if c.min_new_tokens > 0 and sum(self.counts.values()) < c.min_new_tokens and self.stop_ids.size:
            logits[self.stop_ids] = -np.inf
        if c.repetition_penalty != 1.0:
            ids = self.prompt_unique
            if generated:
                ids = np.union1d(ids, np.fromiter(self.counts.keys(), dtype=np.int64))
            self._penalize(logits, ids, c.repetition_penalty, True)
        if generated and (c.presence_penalty != 0.0 or c.frequency_penalty != 0.0):
            ids = np.fromiter(self.counts.keys(), dtype=np.int64)
            if c.presence_penalty != 0.0:
                self._penalize(logits, ids, c.presence_penalty, False)
            if c.frequency_penalty != 0.0:
                counts = np.fromiter(self.counts.values(), dtype=np.float32)
                self._penalize(logits, ids, c.frequency_penalty * counts, False)
        if not c.do_sample or c.temperature <= 0:
            token = int(np.argmax(logits))
        else:
            candidates = np.arange(logits.shape[0])
            values = logits
            if 0 < c.top_k < values.shape[0]:
                top = np.argpartition(values, -c.top_k)[-c.top_k :]
                candidates, values = top, values[top]
            probs = np.exp((values - values.max()) / c.temperature)
            probs /= probs.sum()
            if c.min_p > 0:
                keep = probs >= c.min_p * probs.max()
                candidates, probs = candidates[keep], probs[keep]
            if c.top_p < 1.0:
                order = np.lexsort((candidates, -probs))
                candidates, probs = candidates[order], probs[order]
                cut = int(np.searchsorted(np.cumsum(probs), c.top_p)) + 1
                candidates, probs = candidates[:cut], probs[:cut]
            token = int(candidates[self.rng.choice(probs.shape[0], p=probs / probs.sum())])
        self.counts[token] = self.counts.get(token, 0) + 1
        return token


def _streamer_stops(status: Any) -> bool:
    if status is None:
        return False
    if isinstance(status, bool):
        return status
    name = getattr(status, "name", str(status))
    return name in ("STOP", "CANCEL", "TOOL_CALL_STOP")


# ---------------------------------------------------------------------------------------------- pipeline
class Qwen4MoePipeline:
    """Generation for a Qwen4-MoE Hugging Face checkpoint on CPU or GPU, without OpenVINO GenAI.

    :param model_dir: Hugging Face checkpoint folder (config.json with model_type qwen4_moe, *.safetensors,
        tokenizer, preprocessor configs).
    :param device: Device for the language, text-embedding and vision models. The n-gram embedding model
        always runs on CPU (its 64-bit hash is exact only there).
    :param properties: Compile properties for the device models (CACHE_DIR is also used for the built IR).
    :param ir_cache_dir: Where to keep the built IR; defaults to ``<CACHE_DIR>/qwen4_moe_ir`` when CACHE_DIR is set.
    :param max_num_batched_tokens: Prefill chunk size; None processes the whole prompt in one step.
    :param enable_prefix_caching: Continue from the cached sequence when a new prompt extends it.
    :param initial_cache_tokens: KV blocks allocated up front (in tokens); the cache grows on demand.
    :param max_cache_tokens / max_cache_bytes: Upper bound of the KV cache; a longer sequence fails.
    :param weight_format: None/"fp16", "int8" or "int4": NNCF weight compression as ``optimum-cli export openvino
        --weight-format`` applies it (``group_size``, ``ratio``, ``sym`` for int4); see ``compression.py``.
    """

    def __init__(
        self,
        model_dir: str | Path,
        device: str = "CPU",
        properties: Optional[Dict[str, Any]] = None,
        ir_cache_dir: Optional[str | Path] = None,
        max_num_batched_tokens: Optional[int] = None,
        enable_prefix_caching: bool = True,
        initial_cache_tokens: int = 4096,
        max_cache_tokens: Optional[int] = None,
        max_cache_bytes: Optional[int] = None,
        weight_format: Optional[str] = None,
        group_size: Optional[int] = None,
        ratio: Optional[float] = None,
        sym: bool = False,
        core: Optional[ov.Core] = None,
    ):
        start = time.perf_counter()
        self.model_dir = Path(model_dir)
        self.device = device
        self.config = ModelConfig.from_dir(self.model_dir)
        self.processor = Qwen4MoeProcessor(self.model_dir, self.config)
        self.tokenizer = self.processor.tokenizer
        self.generation_config = GenerationConfig.from_model_dir(self.model_dir)
        self.max_num_batched_tokens = max_num_batched_tokens
        self.enable_prefix_caching = enable_prefix_caching
        properties = dict(properties or {})
        if ir_cache_dir is None and properties.get("CACHE_DIR"):
            ir_cache_dir = Path(properties["CACHE_DIR"]) / "qwen4_moe_ir"
        self.core = core or ov.Core()
        self.compression = {"weight_format": weight_format or "fp16", "group_size": group_size, "ratio": ratio, "sym": bool(sym)}

        models = self._load_models(ir_cache_dir)
        self.lm = PagedLanguageModel(
            models["language"],
            self.core,
            device,
            properties,
            initial_tokens=initial_cache_tokens,
            max_cache_tokens=max_cache_tokens,
            prepared=True,
            max_cache_bytes=max_cache_bytes,
        )
        self.text_embeddings = self.core.compile_model(models["text_embeddings"], device, properties)
        self._embed_request = self.text_embeddings.create_infer_request()
        self.ngram = None
        if "ngram_embeddings" in models:
            cpu_properties = {k: v for k, v in properties.items() if k == "CACHE_DIR"}
            self.ngram = self.core.compile_model(models["ngram_embeddings"], "CPU", cpu_properties)
            self._ngram_request = self.ngram.create_infer_request()
            self.ngram_context = self.ngram.input("ngram_history").get_partial_shape()[1].get_length()
        self.vision = None
        if "vision_embeddings_merger" in models:
            self.vision = {
                role: self.core.compile_model(models[role], device, properties).create_infer_request()
                for role in ("vision_embeddings", "vision_embeddings_pos", "vision_embeddings_merger")
            }
        self.hidden_size = self.config.text.hidden_size
        self.eos_token_id = self.config.text.eos_token_id

        # Prefix cache: what the paged caches hold for the last sequence.
        self._cached_ids: List[int] = []
        self._cached_vision: List[str] = []
        self.load_time_ms = (time.perf_counter() - start) * 1000.0
        logger.info("Qwen4-MoE pipeline ready on %s in %.1f s", device, self.load_time_ms / 1000.0)

    # ------------------------------------------------------------------ models
    def _checkpoint_digest(self) -> str:
        digest = hashlib.sha256(IR_FORMAT_VERSION.encode())
        digest.update(ov.get_version().encode())
        digest.update(json.dumps(self.compression, sort_keys=True).encode())
        for path in sorted(self.model_dir.glob("*.safetensors")) + [self.model_dir / "config.json"]:
            stat = path.stat()
            digest.update(f"{path.name}:{stat.st_size}:{stat.st_mtime_ns}".encode())
        return digest.hexdigest()[:16]

    def _load_models(self, ir_cache_dir: Optional[str | Path]) -> Dict[str, ov.Model]:
        cache = Path(ir_cache_dir) / self._checkpoint_digest() if ir_cache_dir else None
        if cache is not None and (cache / "done").exists():
            logger.info("Reading the built Qwen4-MoE IR from %s", cache)
            models = {role: self.core.read_model(cache / name) for role, name in _MODEL_FILES.items() if (cache / name).exists()}
        else:
            from .graph import build_models

            logger.info("Building the Qwen4-MoE graphs from %s", self.model_dir)
            if self.compression["weight_format"] == "fp16":
                models = build_models(str(self.model_dir))
            else:
                # As the exporter does: quantize from float32 weights, then save the rest as f16.
                from .compression import compress_models
                from .graph import finalize

                models = compress_models(build_models(str(self.model_dir), keep_f32=True), **self.compression)
                for model in models.values():
                    finalize(model)
            if cache is not None:
                cache.mkdir(parents=True, exist_ok=True)
                for role, model in models.items():
                    ov.save_model(model, cache / _MODEL_FILES[role], compress_to_fp16=False)
                (cache / "done").write_text(self._checkpoint_digest())
                models = {role: self.core.read_model(cache / _MODEL_FILES[role]) for role in models}
        prepare_model_for_paged_attention(models["language"])
        return models

    # ------------------------------------------------------------------ sub-model calls
    def embed_tokens(self, ids: np.ndarray) -> np.ndarray:
        self._embed_request.set_tensor("input", ov.Tensor(np.ascontiguousarray(ids, dtype=np.int64).reshape(1, -1)))
        self._embed_request.infer()
        return self._embed_request.get_tensor("inputs_embeds").data[0]

    def ngram_embeddings(self, ids: np.ndarray, history: np.ndarray):
        request = self._ngram_request
        request.set_tensor("input_ids", ov.Tensor(np.ascontiguousarray(ids, dtype=np.int64).reshape(1, -1)))
        request.set_tensor("ngram_history", ov.Tensor(np.ascontiguousarray(history, dtype=np.int64).reshape(1, -1)))
        request.infer()
        return np.array(request.get_tensor("ngram_embeddings").data[0]), np.array(request.get_tensor("new_ngram_history").data)

    def encode_vision(self, items: Sequence[VisionItem]) -> List[np.ndarray]:
        """Vision features of several items in one merger run (videos first, then images, as the VLM pipeline
        batches them); returns one [tokens, hidden] array per item, in the order given."""
        if self.vision is None:
            raise ValueError("This checkpoint has no vision tower")
        if not items:
            return []
        run_order = sorted(range(len(items)), key=lambda i: 0 if items[i].kind == "video" else 1)
        ordered = [items[i] for i in run_order]
        side = self.processor.vision_inputs([item.grid_thw for item in ordered])

        patch = self.vision["vision_embeddings"]
        pixels = ordered[0].pixel_values if len(ordered) == 1 else np.concatenate([it.pixel_values for it in ordered])
        patch.set_tensor("hidden_states", ov.Tensor(np.ascontiguousarray(pixels, dtype=np.float32), shared_memory=True))
        patch.infer()
        hidden = np.array(patch.get_tensor("last_hidden_state").data, dtype=np.float32)

        pos = self.vision["vision_embeddings_pos"]
        pos.set_tensor("input", ov.Tensor(side["pos_indices"], shared_memory=True))
        pos.infer()
        taps = pos.get_tensor("last_hidden_state").data  # [4, N, hidden]
        weighted = np.zeros_like(hidden)
        for corner in range(4):
            weighted += side["pos_weights"][corner][:, None] * taps[corner]
        hidden += weighted

        merger = self.vision["vision_embeddings_merger"]
        merger.set_tensor("hidden_states", ov.Tensor(hidden, shared_memory=True))
        merger.set_tensor("attention_mask", ov.Tensor(side["attention_mask"], shared_memory=True))
        merger.set_tensor("rotary_pos_emb", ov.Tensor(side["rotary_pos_emb"], shared_memory=True))
        merger.infer()
        merged = np.array(merger.get_tensor("last_hidden_state").data)

        unit = self.processor.merge_size**2
        sizes = [int(np.prod(it.grid_thw)) // unit for it in ordered]
        parts = np.split(merged, np.cumsum(sizes)[:-1])
        features: List[Optional[np.ndarray]] = [None] * len(items)
        for position, index in enumerate(run_order):
            features[index] = parts[position]
        return features

    @staticmethod
    def _vision_key(item: VisionItem) -> str:
        digest = hashlib.sha1(np.ascontiguousarray(item.pixel_values).view(np.uint8))
        digest.update(repr((item.kind, item.grid_thw, item.frames_indices, item.fps)).encode())
        return digest.hexdigest()

    # ------------------------------------------------------------------ generation
    def preprocess(
        self,
        images: Sequence[Any] = (),
        videos: Sequence[Any] = (),
        video_fps: Optional[Sequence[Optional[float]]] = None,
        image_kwargs: Optional[Dict[str, Any]] = None,
        video_kwargs: Optional[Dict[str, Any]] = None,
    ):
        """Hugging Face preprocessing of raw images (PIL / HWC arrays) and videos ([T, H, W, 3] arrays)."""
        image_items = self.processor.preprocess_images(images, **(image_kwargs or {})) if images else []
        video_items = self.processor.preprocess_videos(videos, fps=video_fps, **(video_kwargs or {})) if videos else []
        return image_items, video_items

    def generate(self, prompt: str, *args, **kwargs) -> GenerationResult:
        """See ``_generate``; a failure drops the prefix cache, whose state is then unknown."""
        try:
            return self._generate(prompt, *args, **kwargs)
        except BaseException:
            self.reset_cache()
            raise

    def _generate(
        self,
        prompt: str,
        images: Sequence[VisionItem] = (),
        videos: Sequence[VisionItem] = (),
        generation_config: Optional[GenerationConfig] = None,
        streamer: Any = None,
        preprocess_ms: float = 0.0,
    ) -> GenerationResult:
        """Generate from a templated prompt and preprocessed images/videos (``processor.preprocess_*``).

        The prompt carries one ``<|vision_start|><|image_pad|><|vision_end|>`` per image and one
        ``<|vision_start|><|video_pad|><|vision_end|>`` per video where they belong; items without a tag go first.
        ``streamer`` is a callable taking a token id, or an object with ``write(token_id)`` / ``end()``; a true
        return (or a STOP / CANCEL status) ends generation.
        """
        config = generation_config or self.generation_config
        metrics = PerfMetrics(load_time_ms=self.load_time_ms, preprocess_ms=preprocess_ms)
        start = time.perf_counter()

        text = self.processor.expand_prompt(prompt, images, videos)
        ids = np.asarray(self.tokenizer(text, add_special_tokens=False)["input_ids"], dtype=np.int64)
        if ids.size == 0:
            raise ValueError("The prompt is empty")
        order = self._vision_order(ids, images, videos)
        positions, rope_delta = self.processor.position_ids(ids, order)
        length = ids.shape[0]
        metrics.num_input_tokens = length

        # Prefix reuse: the caches hold exactly self._cached_ids (and the LA state after them).
        keys = [self._vision_key(item) for item in order]
        reuse = 0
        if self.enable_prefix_caching and self._cached_ids and len(self._cached_ids) < length:
            cached = np.asarray(self._cached_ids, dtype=np.int64)
            if np.array_equal(ids[: cached.shape[0]], cached) and keys[: len(self._cached_vision)] == self._cached_vision:
                reuse = cached.shape[0]
        metrics.prefix_cache_hit_tokens = reuse

        embeds = self.embed_tokens(ids[reuse:]).copy()
        vision_start = time.perf_counter()
        self._scatter_vision(embeds, ids, reuse, order)
        metrics.vision_ms = (time.perf_counter() - vision_start) * 1000.0

        ngram = history = None
        if self.ngram is not None:
            history = np.full((1, self.ngram_context), self.eos_token_id, dtype=np.int64)
            ngram, history = self.ngram_embeddings(ids, history)
            ngram = ngram[reuse:]

        # Prefill.
        self._cached_ids = list(ids[:reuse])
        logits = None
        chunk = self.max_num_batched_tokens or length
        for begin in range(reuse, length, chunk):
            end = min(begin + chunk, length)
            logits = self.lm.forward(
                embeds[begin - reuse : end - reuse],
                positions[:, begin:end],
                begin,
                None if ngram is None else ngram[begin - reuse : end - reuse],
            )[0]
            self._cached_ids.extend(int(t) for t in ids[begin:end])
        self._cached_vision = keys

        sampler = Sampler(config, ids, self.lm.vocab_size)
        generated: List[int] = []
        finish_reason = "length"
        write = getattr(streamer, "write", streamer) if streamer is not None else None
        last = time.perf_counter()
        history_ids = list(history.reshape(-1)) if history is not None else []
        past = length
        try:
            while len(generated) < config.max_new_tokens:
                token = sampler.sample(logits)
                now = time.perf_counter()
                if not generated:
                    metrics.ttft_ms = (now - start) * 1000.0
                else:
                    metrics.token_times_ms.append((now - last) * 1000.0)
                last = now
                generated.append(token)
                if not config.ignore_eos and token in config.stop_token_ids:
                    finish_reason = "stop"
                    break
                if write is not None and _streamer_stops(write(token)):
                    finish_reason = "stop"
                    break
                if len(generated) >= config.max_new_tokens:
                    break
                token_ids = np.array([[token]], dtype=np.int64)
                ngram_step = None
                if self.ngram is not None:
                    ngram_step, new_history = self.ngram_embeddings(token_ids, np.asarray(history_ids[-self.ngram_context :]))
                    history_ids.append(token)
                logits = self.lm.forward(
                    self.embed_tokens(token_ids),
                    self.processor.decode_position_ids(past, 1, rope_delta),
                    past,
                    ngram_step,
                )[0]
                past += 1
                self._cached_ids.append(token)
        finally:
            end_fn = getattr(streamer, "end", None)
            if end_fn is not None:
                end_fn()

        metrics.num_generated_tokens = len(generated)
        metrics.generate_ms = (time.perf_counter() - start) * 1000.0
        output_ids = [t for t in generated if config.ignore_eos or t not in config.stop_token_ids]
        text_out = self.tokenizer.decode(output_ids, skip_special_tokens=True)
        return GenerationResult(text_out, generated, finish_reason, metrics)

    def _vision_order(self, ids: np.ndarray, images: Sequence[VisionItem], videos: Sequence[VisionItem]) -> List[VisionItem]:
        """Images and videos in the order their pad runs appear in the prompt."""
        image_id, video_id = self.config.image_token_id, self.config.video_token_id
        order, image_index, video_index = [], 0, 0
        previous = None
        frames_left = 0
        for token in ids:
            token = int(token)
            if token == image_id and previous != image_id:
                order.append(images[image_index])
                image_index += 1
            elif token == video_id and previous != video_id:
                if frames_left == 0:
                    item = videos[video_index]
                    video_index += 1
                    order.append(item)
                    frames_left = item.grid_thw[0]
                frames_left -= 1
            previous = token
        if image_index != len(images) or video_index != len(videos):
            raise ValueError("The tokenized prompt does not hold one pad run per image and per video frame")
        return order

    def _scatter_vision(self, embeds: np.ndarray, ids: np.ndarray, offset: int, order: Sequence[VisionItem]) -> None:
        """Write each item's features over its pad tokens; items fully inside the reused prefix are skipped."""
        image_id, video_id = self.config.image_token_id, self.config.video_token_id
        is_pad = (ids == image_id) | (ids == video_id)
        pad_positions = np.flatnonzero(is_pad)
        cursor = 0
        spans = []
        for item in order:
            t, h, w = item.grid_thw
            count = t * h * w // (self.processor.merge_size**2)
            where = pad_positions[cursor : cursor + count]
            cursor += count
            if where.size and where[-1] >= offset:
                spans.append((item, where))
        for (item, where), features in zip(spans, self.encode_vision([item for item, _ in spans])):
            keep = where >= offset
            embeds[where[keep] - offset] = features[keep]

    def reset_cache(self) -> None:
        self._cached_ids = []
        self._cached_vision = []

    def release(self) -> None:
        self.lm.release()
        self.text_embeddings = self.ngram = self.vision = None
