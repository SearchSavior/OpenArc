"""The contract between CPU preprocessing and the device runtime.

A ``PreparedPrompt`` is everything the language model needs, computed on CPU from the tokenizer, the chat template,
the media and the checkpoint's JSON configs: the token ids, the position ids (and how decoding continues them), the
vision-encoder jobs with every tensor they take, and where each job's output rows go in the prompt. The runtime
never inspects grids, crops, frame counts or placeholder tokens: it runs a job's tensors through its IRs and writes
the rows it gets to the job's ``targets``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, List, Optional

import numpy as np

from src.engine.openvino.vlm.errors import VisionInputError


@dataclass
class VisionJob:
    """One vision-encoder run. ``inputs`` are the encoder's tensors (named as the architecture's ``Vision`` dataflow
    takes them, ``encoders``); ``targets`` the prompt positions its output rows replace, in row order. ``rows`` picks
    the output rows that go to ``targets`` when the encoder also returns rows of padding (all rows by default)."""

    inputs: Dict[str, Any]
    targets: np.ndarray
    modality: str = "image"
    rows: Optional[np.ndarray] = None

    def __post_init__(self) -> None:
        self.targets = np.asarray(self.targets, dtype=np.int64).reshape(-1)
        if self.rows is not None:
            self.rows = np.asarray(self.rows, dtype=np.int64).reshape(-1)
            if self.rows.shape != self.targets.shape:
                raise VisionInputError(f"A vision job keeps {self.rows.shape[0]} rows for {self.targets.shape[0]} targets")


@dataclass
class PreparedPrompt:
    """CPU-side prompt of one sequence.

    ``position_ids`` is [T] or [rows, T]; a generated token at sequence index ``i`` gets position ``i + offset`` on every
    row (``position_offsets`` is a scalar or [rows]). ``token_inputs`` are extra language-model inputs aligned to the
    prompt on axis 0 (e.g. ``token_type_ids`` [T, 1]); generated tokens get zeros. ``embedding_ids`` are the ids looked
    up in the embedding tables when they differ from ``input_ids``. ``features`` keeps the Hugging Face-equivalent
    processor outputs (``pixel_values``, ``image_grid_thw``...) for references and tests.
    """

    input_ids: np.ndarray
    position_ids: Optional[np.ndarray] = None
    position_offsets: Any = 0
    jobs: List[VisionJob] = field(default_factory=list)
    token_inputs: Dict[str, np.ndarray] = field(default_factory=dict)
    embedding_ids: Optional[np.ndarray] = None
    suppressed_token_ids: FrozenSet[int] = frozenset()
    features: Dict[str, Any] = field(default_factory=dict)
    text: Optional[str] = None

    def __post_init__(self) -> None:
        ids = np.asarray(self.input_ids, dtype=np.int64)
        if ids.ndim == 2:
            if ids.shape[0] != 1:
                raise ValueError(f"Only one sequence is supported, got input_ids of shape {ids.shape}")
            ids = ids[0]
        if ids.ndim != 1 or ids.size == 0:
            raise ValueError(f"input_ids must be a non-empty 1-D sequence, got shape {ids.shape}")
        self.input_ids = ids
        total = ids.shape[0]
        if self.position_ids is None:
            self.position_ids = np.arange(total, dtype=np.int64)
        self.position_ids = np.asarray(self.position_ids, dtype=np.int64)
        if self.position_ids.shape[-1] != total:
            raise ValueError(f"position_ids cover {self.position_ids.shape[-1]} tokens, the prompt has {total}")
        self.position_offsets = np.asarray(self.position_offsets, dtype=np.int64)
        if self.embedding_ids is not None:
            self.embedding_ids = np.asarray(self.embedding_ids, dtype=np.int64).reshape(-1)
        seen = np.zeros(total, dtype=bool)
        for job in self.jobs:
            if job.targets.size and (job.targets.min() < 0 or job.targets.max() >= total):
                raise VisionInputError("A vision job targets positions outside the prompt")
            if seen[job.targets].any():
                raise VisionInputError("Two vision jobs target the same prompt position")
            seen[job.targets] = True
        self.suppressed_token_ids = frozenset(int(t) for t in self.suppressed_token_ids)

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])

    @property
    def vision_mask(self) -> np.ndarray:
        mask = np.zeros(len(self), dtype=bool)
        for job in self.jobs:
            mask[job.targets] = True
        return mask

    @property
    def lookup_ids(self) -> np.ndarray:
        return self.input_ids if self.embedding_ids is None else self.embedding_ids

    def decode_positions(self, past_len: int, count: int) -> np.ndarray:
        """Positions of ``count`` generated tokens that follow ``past_len`` processed tokens."""
        row = np.arange(past_len, past_len + count, dtype=np.int64)
        if self.position_ids.ndim == 1:
            return row + int(self.position_offsets.reshape(-1)[0] if self.position_offsets.size else 0)
        rows = self.position_ids.shape[0]
        offsets = np.broadcast_to(self.position_offsets.reshape(-1), (rows,)) if self.position_offsets.size else np.zeros(rows, np.int64)
        return row[None, :] + offsets[:, None]
