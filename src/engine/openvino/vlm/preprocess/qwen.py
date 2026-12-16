"""Qwen3-VL, Qwen3.5 and Qwen4 preprocessing (Hugging Face ``Qwen2VLImageProcessor`` + ``Qwen3VLVideoProcessor`` +
``Qwen3VLProcessor``, and the host math of ``Qwen3VLModel``).

Images and videos are resized to a multiple of ``patch_size * merge_size`` inside a pixel budget, cut into
``temporal_patch_size`` x ``patch_size``² patches laid out merge block by merge block, and each takes
``grid / merge_size²`` placeholder tokens. A video is a run of frame groups, each written as
``<t seconds><|vision_start|><|video_pad|>...<|vision_end|>`` in place of the template's wrapped ``<|video_pad|>``.

The vision job carries everything the exported encoder needs besides the patches: the bilinear lookup into the learned
position table (``pos_indices`` / ``pos_weights``, reordered by ``pos_order``), the block-diagonal attention mask
(one block per frame) and the 2-D rotary angles. Positions are the 3-axis M-RoPE of ``get_rope_index``.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.preprocess.base import Preprocessor, iterate, split_positions
from src.engine.openvino.vlm.preprocess.media import PixelConfig, Video, resize
from src.engine.openvino.vlm.preprocess.prepared import ENCODER_VISION_POS_MERGER, PreparedPrompt, VisionJob
from src.engine.openvino.vlm.text.roles import RoleSpec, TokenRole

Grid = Tuple[int, int, int]


# ------------------------------------------------------------------------------------------------- resizing
def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int) -> Tuple[int, int]:
    """``Qwen2VLImageProcessor`` target size."""
    if max(height, width) / min(height, width) > 200:
        raise VisionInputError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def smart_resize_video(num_frames: int, height: int, width: int, temporal_factor: int, factor: int, min_pixels: int, max_pixels: int) -> Tuple[int, int]:
    """``Qwen3VLVideoProcessor`` target size."""
    if num_frames < temporal_factor:
        raise VisionInputError(f"A video needs at least {temporal_factor} frames, got {num_frames}")
    if height < factor or width < factor:
        scale = max(factor / height, factor / width)
        height, width = int(height * scale), int(width * scale)
    if max(height, width) / min(height, width) > 200:
        raise VisionInputError(f"absolute aspect ratio must be smaller than 200, got {max(height, width) / min(height, width)}")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    t_bar = math.ceil(num_frames / temporal_factor) * temporal_factor
    if t_bar * h_bar * w_bar > max_pixels:
        beta = math.sqrt((t_bar * height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif t_bar * h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (t_bar * height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def size_limits(config: PixelConfig, default_min: int, default_max: int) -> Tuple[int, int]:
    size = config.get("size") or {}
    low = config.get("min_pixels", size.get("shortest_edge", default_min))
    high = config.get("max_pixels", size.get("longest_edge", default_max))
    return int(low), int(high)


# ------------------------------------------------------------------------------------------------- patches
def patchify_frames(frames: np.ndarray, patch: int, merge: int, temporal: int) -> Tuple[np.ndarray, Grid]:
    """float32 [T, C, H, W] -> patches [grid_t * grid_h * grid_w, C * temporal * patch²] in merge-block order
    (last frame repeated up to a multiple of ``temporal``)."""
    if pad := -frames.shape[0] % temporal:
        frames = np.concatenate([frames, np.repeat(frames[-1:], pad, axis=0)], axis=0)
    t, c, h, w = frames.shape
    gt, gh, gw = t // temporal, h // patch, w // patch
    patches = frames.reshape(gt, temporal, c, gh // merge, merge, patch, gw // merge, merge, patch)
    patches = patches.transpose(0, 3, 6, 4, 7, 2, 1, 5, 8)
    return np.ascontiguousarray(patches.reshape(gt * gh * gw, c * temporal * patch * patch)), (gt, gh, gw)


class QwenVisionProcessor:
    """``Qwen2VLImageProcessor`` (images) and ``Qwen3VLVideoProcessor`` (videos) from a checkpoint's configs."""

    def __init__(self, image_config: Dict[str, Any], video_config: Dict[str, Any]):
        self.image = PixelConfig.from_dict(image_config)
        self.video = PixelConfig.from_dict(video_config or image_config)
        self.patch = int(self.image.get("patch_size", 14))
        self.merge = int(self.image.get("merge_size", 2))
        self.temporal = int(self.image.get("temporal_patch_size", 2))
        self.image_min, self.image_max = size_limits(self.image, 56 * 56, 28 * 28 * 1280)
        self.video_patch = int(self.video.get("patch_size", self.patch))
        self.video_merge = int(self.video.get("merge_size", self.merge))
        self.video_temporal = int(self.video.get("temporal_patch_size", self.temporal))
        self.video_min, self.video_max = size_limits(self.video, 128 * 32 * 32, 32 * 32 * 768)
        self.cap_pixels_per_frame = bool(self.video.get("cap_pixels_per_frame", False))
        self.max_video_tokens = int(self.video.get("max_video_tokens", 768))

    def process_images(self, images: Sequence[np.ndarray]) -> Dict[str, np.ndarray]:
        patches, grids = [], []
        factor = self.patch * self.merge
        for image in images:
            if self.image.do_resize:
                h, w = smart_resize(image.shape[0], image.shape[1], factor, self.image_min, self.image_max)
                image = resize(image, h, w, self.image.resample)
            pixels = self.image.pixels(image)[None]
            rows, grid = patchify_frames(pixels, self.patch, self.merge, self.temporal)
            patches.append(rows)
            grids.append(grid)
        return {"pixel_values": np.concatenate(patches, axis=0), "image_grid_thw": np.asarray(grids, dtype=np.int64).reshape(-1, 3)}

    def video_size(self, video: Video) -> Tuple[int, int]:
        factor = self.video_patch * self.video_merge
        max_pixels = self.video_max
        frames = len(video)
        if self.cap_pixels_per_frame:
            per_frame = max(min(self.max_video_tokens * factor * factor, self.video_max // frames), int(self.video_min * 1.05))
            max_pixels = per_frame * frames
        return smart_resize_video(frames, video.height, video.width, self.video_temporal, factor, self.video_min, max_pixels)

    def process_videos(self, videos: Sequence[Video]) -> Dict[str, np.ndarray]:
        patches, grids = [], []
        for video in videos:
            if self.video.do_resize:
                h, w = self.video_size(video)
            else:
                h, w = video.height, video.width
            frames = np.stack([self.video.pixels(resize(frame, h, w, self.video.resample)) for frame in video.frames])
            rows, grid = patchify_frames(frames, self.video_patch, self.video_merge, self.video_temporal)
            patches.append(rows)
            grids.append(grid)
        return {"pixel_values_videos": np.concatenate(patches, axis=0), "video_grid_thw": np.asarray(grids, dtype=np.int64).reshape(-1, 3)}


def group_timestamps(video: Video, temporal: int) -> List[float]:
    """Mid-time of each ``temporal`` frame group (``Qwen3VLProcessor._calculate_timestamps``)."""
    indices = list(video.frames_indices)
    if len(indices) % temporal:
        indices.extend(indices[-1] for _ in range(temporal - len(indices) % temporal))
    fps = video.effective_fps
    stamps = [index / fps for index in indices]
    return [(stamps[i] + stamps[i + temporal - 1]) / 2 for i in range(0, len(stamps), temporal)]


# ------------------------------------------------------------------------------------------------- encoder math
def interpolation_indices_and_weights(grids: Sequence[Grid], num_grid_per_side: int) -> Tuple[np.ndarray, np.ndarray]:
    """Bilinear lookup of the ``num_grid_per_side``² position table for every patch of ``grids``.

    Returns ``indices`` int64 [4, patches] (corners (h0,w0), (h0,w1), (h1,w0), (h1,w1)) and their float32
    ``weights`` [4, patches], in raster order. The linspace reproduces ``torch.linspace`` rounding.
    """
    side = int(num_grid_per_side)
    top = np.float32(side - 1)

    def linspace(n: int) -> np.ndarray:
        if n == 1:
            return np.zeros(1, dtype=np.float32)
        step = np.float32(side - 1) / np.float32(n - 1)
        i = np.arange(n)
        low = i.astype(np.float32) * step
        high = (top - step * (n - 1 - i).astype(np.float32)).astype(np.float32)
        return np.where(i < n // 2, low, high).astype(np.float32)

    all_idx: List[np.ndarray] = []
    all_w: List[np.ndarray] = []
    for t, h, w in grids:
        hs, ws = linspace(h), linspace(w)
        h0, w0 = hs.astype(np.int64), ws.astype(np.int64)
        h1, w1 = np.minimum(h0 + 1, side - 1), np.minimum(w0 + 1, side - 1)
        dh = (hs - h0.astype(np.float32))[:, None]
        dw = (ws - w0.astype(np.float32))[None, :]
        r0, r1 = (h0 * side)[:, None], (h1 * side)[:, None]
        idx = np.stack(
            [
                np.broadcast_to(r0 + w0[None, :], (h, w)),
                np.broadcast_to(r0 + w1[None, :], (h, w)),
                np.broadcast_to(r1 + w0[None, :], (h, w)),
                np.broadcast_to(r1 + w1[None, :], (h, w)),
            ]
        ).reshape(4, -1)
        wts = np.stack([(1 - dh) * (1 - dw), (1 - dh) * dw, dh * (1 - dw), dh * dw]).astype(np.float32).reshape(4, -1)
        all_idx.append(np.tile(idx, (1, t)))
        all_w.append(np.tile(wts, (1, t)))
    return np.concatenate(all_idx, axis=1), np.concatenate(all_w, axis=1)


def merge_order(grids: Sequence[Grid], merge: int) -> np.ndarray:
    """Row permutation from raster patch order to merge-block order, for every grid."""
    order: List[np.ndarray] = []
    offset = 0
    for t, h, w in grids:
        if h % merge or w % merge:
            raise VisionInputError(f"Vision grid {h}x{w} is not divisible by the spatial merge size {merge}")
        base = np.arange(t * h * w).reshape(t, h // merge, merge, w // merge, merge)
        order.append(base.transpose(0, 1, 3, 2, 4).reshape(-1) + offset)
        offset += t * h * w
    return np.concatenate(order) if order else np.zeros(0, dtype=np.int64)


def rotary_pos_emb(grids: Sequence[Grid], merge: int, dim: int, theta: float = 10000.0) -> np.ndarray:
    """2-D vision rotary angles [patches, dim]: ``dim/2`` from the patch row, ``dim/2`` from the column."""
    half = dim // 2
    inv_freq = 1.0 / np.power(np.float32(theta), np.arange(half, dtype=np.float32) / np.float32(half))
    rows: List[np.ndarray] = []
    for t, h, w in grids:
        hpos = np.arange(h)[:, None].repeat(w, 1).reshape(h // merge, merge, w // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
        wpos = np.arange(w)[None, :].repeat(h, 0).reshape(h // merge, merge, w // merge, merge).transpose(0, 2, 1, 3).reshape(-1)
        rows.append(np.tile(np.stack([hpos, wpos], axis=-1), (t, 1)))
    pos = np.concatenate(rows) if rows else np.zeros((0, 2), dtype=np.int64)
    max_grid = int(pos.max()) + 1 if pos.size else 1
    freqs = (np.arange(max_grid, dtype=np.float32)[:, None] * inv_freq[None, :]).astype(np.float32)
    return np.concatenate([freqs[pos[:, 0]], freqs[pos[:, 1]]], axis=-1).astype(np.float32)


def block_attention_mask(grids: Sequence[Grid]) -> np.ndarray:
    """[1, patches, patches] additive mask: 0 within a frame, -inf across frames (HF ``cu_seqlens``)."""
    sizes = [h * w for t, h, w in grids for _ in range(t)]
    total = int(sum(sizes))
    mask = np.full((1, total, total), -np.inf, dtype=np.float32)
    start = 0
    for size in sizes:
        mask[0, start : start + size, start : start + size] = 0.0
        start += size
    return mask


def mrope_positions(
    ids: np.ndarray, image_token: int, video_token: int, image_grids: Sequence[Grid], video_grids: Sequence[Grid], merge: int
) -> Tuple[np.ndarray, int]:
    """Qwen3-VL M-RoPE positions [3, T] and ``rope_delta``.

    Text tokens advance all three axes by one. A run of image / video placeholder tokens takes the next grid (videos
    are split into single frames: Qwen3-VL separates frames with timestamp text); its tokens get
    (start, start + row, start + column) and the next position is ``start + max(rows, columns)``.
    """
    frames: List[Grid] = [(1, h, w) for t, h, w in video_grids for _ in range(int(t))]
    grid_lists = {image_token: list(image_grids), video_token: frames}
    used = {image_token: 0, video_token: 0}
    total = ids.shape[0]
    pos = np.zeros((3, total), dtype=np.int64)
    current = 0
    i = 0
    while i < total:
        token = int(ids[i])
        if token != image_token and token != video_token:
            pos[:, i] = current
            current += 1
            i += 1
            continue
        end = i
        while end < total and ids[end] == token:
            end += 1
        while i < end:  # a run can hold several grids when nothing separates them
            grids = grid_lists[token]
            if used[token] >= len(grids):
                what = "image" if token == image_token else "video frame"
                raise VisionInputError(f"The prompt holds more {what} placeholders than there are {what}s")
            t, h, w = grids[used[token]]
            used[token] += 1
            gh, gw = h // merge, w // merge
            count = t * gh * gw
            if i + count > end:
                raise VisionInputError("Vision placeholder count does not match the image / video grid")
            k = np.arange(count)
            pos[0, i : i + count] = current + k // (gh * gw)
            pos[1, i : i + count] = current + (k // gw) % gh
            pos[2, i : i + count] = current + k % gw
            current += max(gh, gw, t)
            i += count
    for token, grids in grid_lists.items():
        if used[token] != len(grids):
            raise VisionInputError("The prompt holds fewer image / video placeholders than there are images / video frames")
    delta = int(pos.max()) + 1 - total if total else 0
    return pos, delta


def grids_of(value: Any) -> List[Grid]:
    if value is None:
        return []
    return [(int(t), int(h), int(w)) for t, h, w in np.asarray(value, dtype=np.int64).reshape(-1, 3)]


# ------------------------------------------------------------------------------------------------- preprocessor
class QwenVLPreprocessor(Preprocessor):
    """Qwen3-VL: 3-row M-RoPE."""

    model_types = ("qwen3_vl",)
    encoders = (ENCODER_VISION_POS_MERGER,)
    role_specs = (
        RoleSpec.of(TokenRole.IMAGE_PAD, "<|image_pad|>"),
        RoleSpec.of(TokenRole.VIDEO_PAD, "<|video_pad|>"),
        RoleSpec.of(TokenRole.VISION_START, "<|vision_start|>"),
        RoleSpec.of(TokenRole.VISION_END, "<|vision_end|>"),
    )
    role_config_keys = {
        TokenRole.IMAGE_PAD: "image_token_id",
        TokenRole.VIDEO_PAD: "video_token_id",
        TokenRole.VISION_START: "vision_start_token_id",
        TokenRole.VISION_END: "vision_end_token_id",
    }
    position_rows = 3

    def setup(self) -> None:
        self.vision = QwenVisionProcessor(self.image_config, self.video_config)
        vision = self.vision_config
        self.encoder_merge = int(vision.get("spatial_merge_size", self.vision.merge))
        self.num_grid_per_side = int(math.isqrt(int(vision.get("num_position_embeddings", 2304))))
        heads = int(vision.get("num_heads", vision.get("num_attention_heads", 16)))
        head_dim = int(vision.get("head_dim") or int(vision.get("hidden_size", 1152)) // heads)
        self.rotary_dim = head_dim // 2
        self.image_token = self.roles.token(TokenRole.IMAGE_PAD)
        self.video_token = self.roles.token(TokenRole.VIDEO_PAD)
        self.video_wrapper = self.roles.token(TokenRole.VISION_START) + self.video_token + self.roles.token(TokenRole.VISION_END)

    # ------------------------------------------------------------------------ text
    def image_tokens(self, grid: Grid) -> int:
        return int(np.prod(grid)) // self.vision.merge**2

    def video_expansion(self, grid: Grid, video: Video) -> str:
        frame_tokens = (grid[1] * grid[2]) // self.vision.video_merge**2
        stamps = group_timestamps(video, self.vision.video_temporal)
        start, end = self.roles.token(TokenRole.VISION_START), self.roles.token(TokenRole.VISION_END)
        return "".join(f"<{stamps[i]:.1f} seconds>" + start + self.video_token * frame_tokens + end for i in range(grid[0]))

    def expand(self, text: str, images: List[np.ndarray], videos: List[Video]) -> Tuple[str, Dict[str, Any]]:
        features: Dict[str, Any] = {}
        replacements: Dict[str, Any] = {}
        if images:
            features.update(self.vision.process_images(images))
            grids = grids_of(features["image_grid_thw"])
            replacements[self.image_token] = iterate([self.image_token * self.image_tokens(g) for g in grids], "image")
        if videos:
            features.update(self.vision.process_videos(videos))
            grids = grids_of(features["video_grid_thw"])
            # The template wraps each video in vision markers; every frame group gets its own instead.
            text, _ = self.replace_unmarked(text, {self.video_wrapper: lambda: self.video_token})
            replacements[self.video_token] = iterate([self.video_expansion(g, v) for g, v in zip(grids, videos)], "video")
        text, counts = self.replace_unmarked(text, replacements)
        self.expect_counts(counts.get(self.image_token, 0), len(images), "image")
        self.expect_counts(counts.get(self.video_token, 0), len(videos), "video")
        return text, features

    # ------------------------------------------------------------------------ plan
    def vision_job(self, pixels: np.ndarray, grids: List[Grid], targets: np.ndarray, modality: str) -> VisionJob:
        indices, weights = interpolation_indices_and_weights(grids, self.num_grid_per_side)
        return VisionJob(
            {
                "pixel_values": pixels,
                "pos_indices": indices,
                "pos_weights": weights,
                "pos_order": merge_order(grids, self.encoder_merge),
                "attention_mask": block_attention_mask(grids),
                "rotary_pos_emb": rotary_pos_emb(grids, self.encoder_merge, self.rotary_dim),
            },
            targets,
            modality,
            ENCODER_VISION_POS_MERGER,
        )

    def plan(self, ids: np.ndarray, features: Dict[str, Any]) -> PreparedPrompt:
        image_grids = grids_of(features.get("image_grid_thw"))
        video_grids = grids_of(features.get("video_grid_thw"))
        jobs: List[VisionJob] = []
        image_positions = self.positions_of(ids, TokenRole.IMAGE_PAD)
        video_positions = self.positions_of(ids, TokenRole.VIDEO_PAD)
        if image_grids:
            split_positions(image_positions, [self.image_tokens(g) for g in image_grids], "image")
            jobs.append(self.vision_job(features["pixel_values"], image_grids, image_positions, "image"))
        elif image_positions.size:
            raise VisionInputError("The prompt holds image placeholders but no image was given")
        if video_grids:
            split_positions(video_positions, [self.image_tokens(g) for g in video_grids], "video")
            jobs.append(self.vision_job(features["pixel_values_videos"], video_grids, video_positions, "video"))
        elif video_positions.size:
            raise VisionInputError("The prompt holds video placeholders but no video was given")
        if image_grids or video_grids:
            mrope, delta = mrope_positions(
                ids, self.roles.id(TokenRole.IMAGE_PAD), self.roles.id(TokenRole.VIDEO_PAD), image_grids, video_grids, self.vision.merge
            )
        else:
            mrope, delta = self.text_positions(ids.shape[0])[-3:], 0
        positions, offsets = self.with_text_row(mrope, delta)
        return PreparedPrompt(ids, positions, offsets, jobs, features=features)

    def with_text_row(self, mrope: np.ndarray, delta: int) -> Tuple[np.ndarray, np.ndarray]:
        return mrope, np.full(3, delta, dtype=np.int64)


class Qwen3_5Preprocessor(QwenVLPreprocessor):
    """Qwen3.5 / Qwen4: four position rows, a plain text row ahead of the three M-RoPE rows."""

    model_types = ("qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_exp", "qwen4_moe")
    position_rows = 4

    def with_text_row(self, mrope: np.ndarray, delta: int) -> Tuple[np.ndarray, np.ndarray]:
        text = np.arange(mrope.shape[1], dtype=np.int64)[None, :]
        return np.concatenate([text, mrope], axis=0), np.asarray([0, delta, delta, delta], dtype=np.int64)
