"""Unlimited-SVG on OpenVINO: an image and its prompt in, SVG text out, from the IRs `export.py` writes.

One request runs at a time: the vision IR turns the padded global view into the image's tokens, they replace the
image ids' text embeddings, the stateful language model reads the whole prompt, then decodes a token at a time
from its KV cache until EOS, the token budget or a cancel.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import openvino as ov
from PIL import Image
from tokenizers import Tokenizer
from tokenizers.decoders import DecodeStream

from src.engine.openvino.unlimited_svg import prompt as prompts
from src.engine.openvino.unlimited_svg.sampling import Sampler

MANIFEST = "openarc_unlimited_svg.json"
PARTS = ("vision_embeddings", "text_embeddings", "language")


@dataclass
class Prepared:
    """A request's model inputs."""

    prompt: str
    input_ids: list[int]
    image_start: int  # index of the first image id
    pixel_values: np.ndarray  # [1, 3, S, S]


@dataclass
class Generation:
    """Counters of one generate() call, filled as it runs."""

    input_tokens: int = 0
    new_tokens: int = 0
    vision_s: float = 0.0
    ttft_s: float = 0.0  # vision + prefill + first token
    decode_s: float = 0.0  # every step after the first token
    finish_reason: str = "length"  # "stop" at EOS, "cancelled" on a cancel
    tokens: list[int] = field(default_factory=list)


class UnlimitedSVGPipeline:
    def __init__(self, model_dir: str | Path, device: str = "CPU", properties: dict[str, Any] | None = None,
                 core: ov.Core | None = None):
        path = Path(model_dir)
        manifest = path / MANIFEST
        if not manifest.is_file():
            raise FileNotFoundError(f"{path} has no {MANIFEST}: export the model with "
                                    "src.engine.openvino.unlimited_svg.export")
        self.config: dict[str, Any] = json.loads(manifest.read_text())
        core = core or ov.Core()
        properties = dict(properties or {})
        compiled = {}
        for part in PARTS:
            xml = path / f"openvino_{part}_model.xml"
            if not xml.is_file():
                raise FileNotFoundError(f"{path} has no {xml.name}")
            compiled[part] = core.compile_model(xml, device, properties)
        self._vision = compiled["vision_embeddings"].create_infer_request()
        self._text = compiled["text_embeddings"].create_infer_request()
        self._language = compiled["language"].create_infer_request()
        self.tokenizer = Tokenizer.from_file(str(path / "tokenizer.json"))
        self.image_size = int(self.config["image_size"])
        self.image_tokens = int(self.config["image_tokens"])
        self.image_token_id = int(self.config["image_token_id"])
        self.bos_token_id = int(self.config["bos_token_id"])
        self.eos_token_id = int(self.config["eos_token_id"])
        self.max_positions = int(self.config["max_position_embeddings"])

    # ------------------------------------------------------------------ inputs

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text, add_special_tokens=False).ids if text else []

    def prepare_image(self, prompt: str, image: Image.Image) -> Prepared:
        ids, start = prompts.prompt_ids(self.encode, prompt, self.image_token_id, self.image_tokens,
                                        self.bos_token_id)
        if len(ids) >= self.max_positions:
            raise ValueError(f"the prompt takes {len(ids)} tokens, the model's context is {self.max_positions}")
        pixels = prompts.pixel_values(image, self.image_size, self.config["pad_color"], self.config["image_mean"],
                                      self.config["image_std"])
        return Prepared(prompt, ids, start, pixels)

    def prepare(self, messages: Sequence[dict[str, Any]] | None) -> Prepared:
        """A chat request's inputs (`prompt.request_from_messages`); ValueError for one the model cannot answer."""
        prompt, image = prompts.request_from_messages(messages)
        return self.prepare_image(prompt, image)

    # ------------------------------------------------------------------ generation

    def _embed(self, ids: Sequence[int]) -> np.ndarray:
        self._text.infer({"input_ids": np.asarray([ids], dtype=np.int64)})
        return self._text.get_output_tensor(0).data.copy()

    def _step(self, embeds: np.ndarray, start: int) -> np.ndarray:
        positions = np.arange(start, start + embeds.shape[1], dtype=np.int64)[None]
        self._language.infer({"inputs_embeds": embeds, "position_ids": positions})
        return self._language.get_tensor("logits").data[0]

    def generate(self, prepared: Prepared, sampler: Sampler, max_new_tokens: int,
                 cancelled: Callable[[], bool] = lambda: False,
                 stats: Generation | None = None) -> Iterator[int]:
        """Token ids as they are chosen (EOS included when reached); `stats` is filled as it runs."""
        stats = stats if stats is not None else Generation()
        ids = prepared.input_ids
        stats.input_tokens = len(ids)
        budget = max(0, min(max_new_tokens, self.max_positions - len(ids)))
        start = time.perf_counter()
        self._vision.infer({"pixel_values": prepared.pixel_values})
        image = self._vision.get_output_tensor(0).data
        stats.vision_s = time.perf_counter() - start
        if image.shape[1] != self.image_tokens:
            raise RuntimeError(f"the vision model gave {image.shape[1]} tokens, the manifest says {self.image_tokens}")
        embeds = self._embed(ids)
        embeds[0, prepared.image_start:prepared.image_start + self.image_tokens] = image[0]
        self._language.reset_state()
        sampler.observe_prompt(ids)
        logits = self._step(embeds, 0)
        position = len(ids)
        step_start = None
        for _ in range(budget):
            if cancelled():
                stats.finish_reason = "cancelled"
                return
            token = sampler(logits)
            sampler.observe(token)
            now = time.perf_counter()
            if step_start is None:
                stats.ttft_s = now - start
            else:
                stats.decode_s += now - step_start
            stats.new_tokens += 1
            stats.tokens.append(token)
            yield token
            if token == self.eos_token_id:
                stats.finish_reason = "stop"
                return
            step_start = time.perf_counter()
            logits = self._step(self._embed([token]), position)
            position += 1

    def detokenizer(self) -> Callable[[int], str]:
        """A per-request incremental decoder: token id -> the text it completes ('' while a character is partial);
        special tokens (EOS) give no text."""
        stream = DecodeStream(skip_special_tokens=True)

        def step(token: int) -> str:
            return stream.step(self.tokenizer, token) or ""

        return step

    def metrics(self, stats: Generation) -> dict[str, Any]:
        decode_steps = max(stats.new_tokens - 1, 0)
        prefill_s = max(stats.ttft_s - stats.vision_s, 1e-9)
        return {
            "ttft (s)": round(stats.ttft_s, 2),
            "vision (s)": round(stats.vision_s, 2),
            "tpot (ms)": round(1000 * stats.decode_s / decode_steps, 5) if decode_steps else 0.0,
            "prefill_throughput (tokens/s)": round(stats.input_tokens / prefill_s, 2) if stats.ttft_s else 0.0,
            "decode_throughput (tokens/s)": round(decode_steps / stats.decode_s, 5) if stats.decode_s else 0.0,
            "decode_duration (s)": round(stats.decode_s, 5),
            "input_token": stats.input_tokens,
            "new_token": stats.new_tokens,
            "total_token": stats.input_tokens + stats.new_tokens,
            "finish_reason": stats.finish_reason,
        }
