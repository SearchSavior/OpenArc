"""Token sampling with OpenVINO GenAI's logit-processing order (``sampling/logit_processor.hpp``):

suppressed tokens -> EOS penalty until ``min_new_tokens`` -> repetition -> presence -> frequency penalties,
then greedy argmax, or top-k -> temperature -> min-p -> top-p and a multinomial draw.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence

import json
import numpy as np


@dataclass
class GenerationConfig:
    max_new_tokens: Optional[int] = None  # None: up to max_model_len
    min_new_tokens: int = 0
    do_sample: bool = False
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    stop_token_ids: set[int] = field(default_factory=set)
    ignore_eos: bool = False
    rng_seed: Optional[int] = None

    @classmethod
    def from_model_dir(cls, model_dir: str | Path, **overrides) -> "GenerationConfig":
        """Defaults from ``generation_config.json`` (sampling settings and EOS ids), then ``overrides``."""
        config = cls()
        path = Path(model_dir) / "generation_config.json"
        if path.exists():
            data = json.loads(path.read_text(encoding="utf-8"))
            eos = data.get("eos_token_id")
            if eos is not None:
                config.stop_token_ids = set(eos if isinstance(eos, list) else [eos])
            for key in ("do_sample", "temperature", "top_k", "top_p", "min_p", "repetition_penalty"):
                if data.get(key) is not None:
                    setattr(config, key, type(getattr(config, key))(data[key]))
        for key, value in overrides.items():
            if value is None:
                continue
            if not hasattr(config, key):
                raise TypeError(f"Unknown generation option {key!r}")
            setattr(config, key, set(value) if key == "stop_token_ids" else value)
        return config


class Sampler:
    """Greedy or multinomial sampling for one sequence."""

    def __init__(self, config: GenerationConfig, prompt_ids: Sequence[int], suppressed_token_ids: Iterable[int] = ()):
        self.config = config
        self.rng = np.random.default_rng(config.rng_seed)
        self.prompt_unique = np.unique(np.asarray(prompt_ids, dtype=np.int64))
        self.counts: Dict[int, int] = {}
        self.num_generated = 0
        self.stop_ids = np.asarray(sorted(config.stop_token_ids), dtype=np.int64)
        self.suppressed = np.asarray(sorted(set(suppressed_token_ids)), dtype=np.int64)

    @staticmethod
    def _penalize(logits: np.ndarray, ids: np.ndarray, amount, multiplicative: bool) -> None:
        values = logits[ids]
        if multiplicative:
            logits[ids] = np.where(values >= 0, values / amount, values * amount)
        else:
            logits[ids] = np.where(values >= 0, values - amount, values + amount)

    def process(self, logits: np.ndarray) -> np.ndarray:
        """The penalized logits (before top-k / temperature), as a new float32 array."""
        c = self.config
        logits = np.array(logits, dtype=np.float32, copy=True).reshape(-1)
        vocab = logits.shape[0]
        if self.suppressed.size:
            logits[self.suppressed[self.suppressed < vocab]] = -np.inf
        if c.min_new_tokens > 0 and self.num_generated < c.min_new_tokens and self.stop_ids.size:
            logits[self.stop_ids[self.stop_ids < vocab]] = -np.inf
        if c.repetition_penalty != 1.0:
            ids = self.prompt_unique[self.prompt_unique < vocab]
            if self.counts:
                ids = np.union1d(ids, np.fromiter(self.counts.keys(), dtype=np.int64))
            self._penalize(logits, ids, c.repetition_penalty, True)
        if self.counts and (c.presence_penalty != 0.0 or c.frequency_penalty != 0.0):
            ids = np.fromiter(self.counts.keys(), dtype=np.int64)
            if c.presence_penalty != 0.0:
                self._penalize(logits, ids, c.presence_penalty, False)
            if c.frequency_penalty != 0.0:
                counts = np.fromiter(self.counts.values(), dtype=np.float32)
                self._penalize(logits, ids, c.frequency_penalty * counts, False)
        return logits

    def sample(self, logits: np.ndarray) -> int:
        c = self.config
        logits = self.process(logits)
        if not c.do_sample or c.temperature <= 0:
            token = int(np.argmax(logits))
        else:
            candidates = np.arange(logits.shape[0])
            values = logits
            if 0 < c.top_k < values.shape[0]:
                top = np.argpartition(values, -c.top_k)[-c.top_k :]
                candidates, values = top, values[top]
            finite = np.isfinite(values)
            candidates, values = candidates[finite], values[finite]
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
        self.num_generated += 1
        return token

    def is_stop(self, token: int) -> bool:
        return not self.config.ignore_eos and token in self.config.stop_token_ids
