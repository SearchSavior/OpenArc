"""Next-token choice over one row of logits: greedy at temperature 0, else temperature, top-k, top-p sampling, with
repetition, frequency and presence penalties."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


@dataclass
class Sampler:
    temperature: float = 0.0
    top_k: int = 0  # 0 or less: no cut
    top_p: float = 1.0
    repetition_penalty: float = 1.0  # CTRL / transformers style, over the prompt's text and the output
    frequency_penalty: float = 0.0  # OpenAI style, over the output
    presence_penalty: float = 0.0
    seed: int | None = None
    _rng: np.random.Generator = field(init=False, repr=False)
    _counts: dict[int, int] = field(init=False, repr=False, default_factory=dict)
    _seen: set = field(init=False, repr=False, default_factory=set)

    def __post_init__(self):
        self._rng = np.random.default_rng(self.seed)

    @property
    def greedy(self) -> bool:
        return self.temperature is None or self.temperature <= 0

    def observe_prompt(self, ids) -> None:
        """Prompt tokens the repetition penalty covers."""
        self._seen.update(int(i) for i in ids)

    def observe(self, token: int) -> None:
        self._seen.add(token)
        self._counts[token] = self._counts.get(token, 0) + 1

    def _penalised(self, logits: np.ndarray) -> np.ndarray:
        if self.repetition_penalty != 1.0 and self._seen:
            ids = np.fromiter(self._seen, dtype=np.int64)
            ids = ids[ids < logits.shape[0]]
            picked = logits[ids]
            logits[ids] = np.where(picked > 0, picked / self.repetition_penalty, picked * self.repetition_penalty)
        if (self.frequency_penalty or self.presence_penalty) and self._counts:
            ids = np.fromiter(self._counts.keys(), dtype=np.int64)
            counts = np.fromiter(self._counts.values(), dtype=np.float32)
            logits[ids] -= counts * self.frequency_penalty + self.presence_penalty
        return logits

    def __call__(self, logits: np.ndarray) -> int:
        logits = self._penalised(np.array(logits, dtype=np.float32).reshape(-1))
        if self.greedy:
            return int(np.argmax(logits))
        logits = logits / self.temperature
        candidates = np.arange(logits.shape[0])
        if self.top_k and 0 < self.top_k < logits.shape[0]:
            candidates = np.argpartition(logits, -self.top_k)[-self.top_k:]
        order = candidates[np.argsort(-logits[candidates], kind="stable")]
        picked = logits[order]
        probs = np.exp(picked - picked[0])
        probs /= probs.sum()
        if self.top_p < 1.0:
            keep = int(np.searchsorted(np.cumsum(probs), self.top_p) + 1)
            order, probs = order[:keep], probs[:keep] / probs[:keep].sum()
        return int(order[self._rng.choice(len(order), p=probs)])
