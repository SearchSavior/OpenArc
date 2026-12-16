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


#: ``vision_embeddings`` called once with the job's tensors (inputs named as the IR's).
ENCODER_VISION = "vision"
#: Qwen-style: ``vision_embeddings`` on ``pixel_values``, plus the position embedding interpolated from the
#: ``vision_embeddings_pos`` rows at ``pos_indices`` with ``pos_weights`` and put in ``pos_order``, then
#: ``vision_embeddings_merger`` with ``attention_mask`` and ``rotary_pos_emb``; may emit deepstack features.
ENCODER_VISION_POS_MERGER = "vision_pos_merger"
#: MiniCPM-V classic: ``vision_embeddings`` on a padded crop batch, its rows gathered by ``feature_index`` (-1: zeros)
#: into the ``resampler`` batch with ``pos_embed`` and ``key_padding_mask`` (``True``: padding).
ENCODER_VISION_RESAMPLER = "vision_resampler"


@dataclass
class VisionJob:
    """One vision-encoder run. ``inputs`` are the encoder's tensors (named as ``encoder`` documents them); ``targets``
    the prompt positions its output rows replace, one per row, in row order."""

    inputs: Dict[str, Any]
    targets: np.ndarray
    modality: str = "image"
    encoder: str = ENCODER_VISION

    def __post_init__(self) -> None:
        self.targets = np.asarray(self.targets, dtype=np.int64).reshape(-1)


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
