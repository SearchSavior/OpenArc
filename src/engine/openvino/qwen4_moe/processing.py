"""Python preprocessing for every Qwen4-MoE input modality.

* Text: the model's Hugging Face tokenizer and chat template.
* Images: the Qwen2-VL image processor from ``preprocessor_config.json`` (resize, normalize, patchify in
  spatial-merge order).
* Videos: the Qwen3-VL video processor from ``video_preprocessor_config.json`` (frame sampling, resize, normalize,
  patchify), with the sampled frame indices kept for the timestamps in the prompt.
* Vision-tower side inputs computed in numpy: bilinear (align_corners) interpolation taps into the learned position
  table, axial rotary angles, the per-frame block-diagonal attention mask.
* Prompt expansion and the four-row M-RoPE position ids, as the OpenVINO GenAI Qwen4 inputs embedder builds them.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from .weights import ModelConfig

logger = logging.getLogger(__name__)

IMAGE_TAG = "<|vision_start|><|image_pad|><|vision_end|>"
VIDEO_TAG = "<|vision_start|><|video_pad|><|vision_end|>"
VISION_START = "<|vision_start|>"
VISION_END = "<|vision_end|>"
IMAGE_PAD = "<|image_pad|>"
VIDEO_PAD = "<|video_pad|>"
DEFAULT_VIDEO_FPS = 24.0


@dataclass
class VisionItem:
    """One preprocessed image or video: processor patches and their grid."""

    kind: str  # "image" or "video"
    pixel_values: np.ndarray  # [t * h * w, C * T * P * P]
    grid_thw: Tuple[int, int, int]
    frames_indices: List[int] = field(default_factory=list)
    fps: Optional[float] = None


def _to_numpy(value: Any) -> np.ndarray:
    return value.numpy() if hasattr(value, "numpy") else np.asarray(value)


def _rgb(image: Any) -> Any:
    if hasattr(image, "convert") and hasattr(image, "size"):
        return image.convert("RGB")
    array = np.asarray(getattr(image, "data", image))
    if array.ndim == 4 and array.shape[0] == 1:
        array = array[0]
    if array.ndim != 3:
        raise ValueError(f"Expected an HWC image, got shape {array.shape}")
    return array


def _video_array(video: Any) -> np.ndarray:
    if isinstance(video, (list, tuple)):
        return np.stack([np.asarray(_rgb(frame)) for frame in video])
    array = np.asarray(getattr(video, "data", video))
    if array.ndim != 4:
        raise ValueError(f"Expected a [frames, height, width, channels] video, got shape {array.shape}")
    return array


def _split_by_grid(pixel_values: np.ndarray, grid_thw: np.ndarray) -> List[Tuple[np.ndarray, Tuple[int, int, int]]]:
    pixel_values = np.ascontiguousarray(pixel_values, dtype=np.float32)
    grids = [tuple(int(v) for v in row) for row in np.asarray(grid_thw).reshape(-1, 3)]
    offsets = np.cumsum([0] + [t * h * w for t, h, w in grids])
    if offsets[-1] != pixel_values.shape[0]:
        raise ValueError(f"pixel_values has {pixel_values.shape[0]} rows but grid_thw adds up to {offsets[-1]}")
    return [(pixel_values[offsets[i] : offsets[i + 1]], grids[i]) for i in range(len(grids))]


class Qwen4MoeProcessor:
    def __init__(self, model_dir: str | Path, config: Optional[ModelConfig] = None, tokenizer: Any = None):
        self.model_dir = Path(model_dir)
        self.config = config or ModelConfig.from_dir(self.model_dir)
        self._tokenizer = tokenizer
        self._image_processor = None
        self._video_processor = None
        self._side_cache: dict = {}
        vision = self.config.vision
        self.merge_size = vision.spatial_merge_size if vision else 2
        self.temporal_patch_size = vision.temporal_patch_size if vision else 2
        if vision is not None:
            self.num_grid_per_side = int(vision.num_position_embeddings**0.5)
            spatial_dim = vision.head_dim // 2
            self._inv_freq = 1.0 / (
                vision.rope_theta ** (np.arange(0, spatial_dim, 2, dtype=np.float32) / np.float32(spatial_dim))
            ).astype(np.float32)

    # ------------------------------------------------------------ HF parts
    @property
    def tokenizer(self):
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(self.model_dir)
        return self._tokenizer

    @property
    def image_processor(self):
        if self._image_processor is None:
            from transformers import AutoImageProcessor

            self._image_processor = AutoImageProcessor.from_pretrained(self.model_dir)
        return self._image_processor

    @property
    def video_processor(self):
        if self._video_processor is None:
            if (self.model_dir / "video_preprocessor_config.json").exists():
                from transformers import AutoVideoProcessor

                self._video_processor = AutoVideoProcessor.from_pretrained(self.model_dir)
            else:
                from transformers.models.qwen3_vl.video_processing_qwen3_vl import Qwen3VLVideoProcessor

                image_config = json.loads((self.model_dir / "preprocessor_config.json").read_text())
                shared = {
                    k: image_config[k]
                    for k in ("patch_size", "temporal_patch_size", "merge_size", "image_mean", "image_std")
                    if k in image_config
                }
                logger.warning("No video_preprocessor_config.json in %s; Qwen3-VL video defaults with %s", self.model_dir, shared)
                self._video_processor = Qwen3VLVideoProcessor(**shared)
        return self._video_processor

    def preprocess_images(self, images: Sequence[Any], **kwargs) -> List[VisionItem]:
        images = [_rgb(image) for image in images]
        if not images:
            return []
        out = self.image_processor(images=images, return_tensors="np", **kwargs)
        return [
            VisionItem("image", pv, grid)
            for pv, grid in _split_by_grid(_to_numpy(out["pixel_values"]), _to_numpy(out["image_grid_thw"]))
        ]

    def preprocess_videos(self, videos: Sequence[Any], fps: Optional[Sequence[Optional[float]]] = None, **kwargs) -> List[VisionItem]:
        videos = [_video_array(video) for video in videos]
        if not videos:
            return []
        fps = list(fps) if fps is not None else [None] * len(videos)
        if len(fps) != len(videos):
            raise ValueError(f"Got {len(fps)} fps values for {len(videos)} videos")
        metadata = [
            {"total_num_frames": int(v.shape[0]), "fps": None if r is None else float(r)} for v, r in zip(videos, fps)
        ]
        out = self.video_processor(videos=videos, video_metadata=metadata, return_metadata=True, return_tensors="np", **kwargs)
        sampled = out.get("video_metadata") or [None] * len(videos)
        items = []
        for (pv, grid), meta, rate in zip(
            _split_by_grid(_to_numpy(out["pixel_values_videos"]), _to_numpy(out["video_grid_thw"])), sampled, fps
        ):
            indices, meta_fps = [], rate
            if meta is not None:
                get = meta.get if isinstance(meta, dict) else lambda k, d=None: getattr(meta, k, d)
                raw = get("frames_indices", None)
                if raw is not None:
                    indices = [int(i) for i in np.asarray(raw).reshape(-1)]
                if get("fps", None) is not None:
                    meta_fps = float(get("fps"))
            if not indices:
                indices = list(range(grid[0] * self.temporal_patch_size))
            items.append(VisionItem("video", pv, grid, indices, meta_fps))
        return items

    # ------------------------------------------------------------ prompt
    def video_timestamps(self, item: VisionItem) -> List[float]:
        """Mid-point time of each temporal group (GenAI/HF compute it with the merge size as the group size)."""
        fps = item.fps if item.fps else DEFAULT_VIDEO_FPS
        group = self.merge_size
        indices = list(item.frames_indices)
        if len(indices) % group:
            indices += [indices[-1]] * (group - len(indices) % group)
        return [np.float32(indices[i] + indices[i + group - 1]) / np.float32(2.0) / np.float32(fps) for i in range(0, len(indices), group)]

    def expanded_tag(self, item: VisionItem) -> str:
        t, h, w = item.grid_thw
        per_frame = h * w // (self.merge_size**2)
        if item.kind == "image":
            return VISION_START + IMAGE_PAD * (t * per_frame) + VISION_END
        timestamps = self.video_timestamps(item)
        if len(timestamps) != t:
            raise ValueError(f"Video has {t} temporal groups but {len(timestamps)} timestamps")
        return "".join(f"<{ts:.1f} seconds>" + VISION_START + VIDEO_PAD * per_frame + VISION_END for ts in timestamps)

    def expand_prompt(self, prompt: str, images: Sequence[VisionItem], videos: Sequence[VisionItem]) -> str:
        """Replace each image/video tag with its expanded form, in order; items without a tag are prepended."""
        image_tags, video_tags = prompt.count(IMAGE_TAG), prompt.count(VIDEO_TAG)
        if image_tags > len(images) or video_tags > len(videos):
            raise ValueError(
                f"The prompt has {image_tags} image and {video_tags} video tags for {len(images)} images and {len(videos)} videos"
            )
        prefix = IMAGE_TAG * (len(images) - image_tags) + VIDEO_TAG * (len(videos) - video_tags)
        prompt = prefix + prompt
        out, image_index, video_index, cursor = [], 0, 0, 0
        while True:
            i = prompt.find(IMAGE_TAG, cursor)
            v = prompt.find(VIDEO_TAG, cursor)
            if i < 0 and v < 0:
                out.append(prompt[cursor:])
                break
            if v < 0 or (0 <= i < v):
                out.append(prompt[cursor:i])
                out.append(self.expanded_tag(images[image_index]))
                image_index += 1
                cursor = i + len(IMAGE_TAG)
            else:
                out.append(prompt[cursor:v])
                out.append(self.expanded_tag(videos[video_index]))
                video_index += 1
                cursor = v + len(VIDEO_TAG)
        return "".join(out)

    # ------------------------------------------------------------ positions
    def position_ids(self, input_ids: np.ndarray, items_in_order: Sequence[VisionItem]) -> Tuple[np.ndarray, int]:
        """[4, L] M-RoPE positions and rope_delta for a prompt (GenAI InputsEmbedderQwen4_Exp::create_position_ids).

        Row 0 counts tokens; rows 1-3 (t, h, w) give each vision run its grid coordinates and advance by
        max(h, w) after it. ``items_in_order`` are the prompt's images and videos in prompt order.
        """
        tokens = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        length = tokens.shape[0]
        positions = np.empty((4, length), dtype=np.int64)
        positions[0] = np.arange(length)
        image_id, video_id = self.config.image_token_id, self.config.video_token_id
        grids = []
        for item in items_in_order:
            t, h, w = item.grid_thw
            grids.extend([(1, h, w)] * t if item.kind == "video" else [(t, h, w)])
        kinds = []
        for item in items_in_order:
            kinds.extend(["video"] * item.grid_thw[0] if item.kind == "video" else ["image"])
        grid_index = 0
        current = 0
        start = 0
        is_vision = (tokens == image_id) | (tokens == video_id)
        while start < length:
            if not is_vision[start]:
                # run of text tokens
                end = start
                while end < length and not is_vision[end]:
                    end += 1
                positions[1:, start:end] = current + np.arange(end - start)
                current += end - start
                start = end
                continue
            token = tokens[start]
            end = start + 1
            while end < length and tokens[end] == token:
                end += 1
            if grid_index >= len(grids):
                raise ValueError("The prompt has more vision runs than images/video frames")
            expected = "image" if token == image_id else "video"
            if kinds[grid_index] != expected:
                raise ValueError(f"Vision run {grid_index} is a {expected} run, the inputs give a {kinds[grid_index]}")
            t, h, w = grids[grid_index]
            grid_index += 1
            gh, gw = h // self.merge_size, w // self.merge_size
            if end - start != t * gh * gw:
                raise ValueError(f"Vision placeholder run of {end - start} tokens does not match grid {t}x{h}x{w}")
            offset = np.arange(end - start)
            positions[1, start:end] = current + offset // (gh * gw)
            positions[2, start:end] = current + (offset // gw) % gh
            positions[3, start:end] = current + offset % gw
            current += max(gh, gw)
            start = end
        if grid_index != len(grids):
            raise ValueError("The prompt's vision runs do not match the images/videos")
        rope_delta = int(positions[1:].max()) + 1 - length
        return positions, rope_delta

    @staticmethod
    def decode_position_ids(history: int, count: int, rope_delta: int) -> np.ndarray:
        positions = np.empty((4, count), dtype=np.int64)
        positions[0] = history + np.arange(count)
        positions[1:] = history + rope_delta + np.arange(count)
        return positions

    # ------------------------------------------------------------ vision tower side inputs
    def vision_inputs(self, grids: Sequence[Tuple[int, int, int]]) -> dict:
        """Side inputs of the vision tower for items run together, in the order given.

        pos_indices / pos_weights [4, N]: bilinear (align_corners) taps into the learned position table, patches in
        spatial-merge order. rotary_pos_emb [N, head_dim / 2]: axial (h, w) angles. attention_mask [1, N, N]: 0 within
        a frame (one temporal patch of one item), -inf across.
        """
        grids = tuple(tuple(int(v) for v in grid) for grid in grids)
        cached = self._side_cache.get(grids)
        if cached is not None:
            return cached
        side_inputs = self._vision_inputs(grids)
        if len(self._side_cache) >= 8:
            self._side_cache.pop(next(iter(self._side_cache)))
        self._side_cache[grids] = side_inputs
        return side_inputs

    def _vision_inputs(self, grids: Tuple[Tuple[int, int, int], ...]) -> dict:
        merge, side = self.merge_size, self.num_grid_per_side
        rows, cols = [], []
        heights, widths = [], []
        for t, h, w in grids:
            within = np.arange(t * h * w) % (h * w)
            blocks_w = w // merge
            in_col = within % merge
            in_row = (within // merge) % merge
            block_col = (within // (merge * merge)) % blocks_w
            block_row = within // (merge * merge * blocks_w)
            rows.append(block_row * merge + in_row)
            cols.append(block_col * merge + in_col)
            heights.append(np.full(t * h * w, h))
            widths.append(np.full(t * h * w, w))
        row, col = np.concatenate(rows), np.concatenate(cols)
        height, width = np.concatenate(heights), np.concatenate(widths)

        def taps(index: np.ndarray, size: np.ndarray):
            src = index.astype(np.float32) * np.float32(side - 1) / np.maximum(size - 1, 1).astype(np.float32)
            floor = np.floor(src)
            raw = floor.astype(np.int64)[:, None] + np.arange(2)
            weights = np.clip(1 - np.abs(src[:, None] - floor[:, None] - np.arange(2)), 0, None).astype(np.float32)
            return np.clip(raw, 0, side - 1), weights

        h_taps, h_weights = taps(row, height)
        w_taps, w_weights = taps(col, width)
        indices = (h_taps[:, :, None] * side + w_taps[:, None, :]).reshape(-1, 4)
        weights = (h_weights[:, :, None] * w_weights[:, None, :]).reshape(-1, 4)

        freqs = np.stack([row, col], axis=-1).astype(np.float32)[..., None] * self._inv_freq  # [N, 2, hd/4]
        rotary = freqs.reshape(freqs.shape[0], -1).astype(np.float32)

        total = row.shape[0]
        mask = np.full((1, total, total), -np.inf, dtype=np.float32)
        begin = 0
        for t, h, w in grids:
            for _ in range(t):
                mask[0, begin : begin + h * w, begin : begin + h * w] = 0.0
                begin += h * w
        return {
            "pos_indices": np.ascontiguousarray(indices.T),
            "pos_weights": np.ascontiguousarray(weights.T),
            "rotary_pos_emb": rotary,
            "attention_mask": mask,
        }
