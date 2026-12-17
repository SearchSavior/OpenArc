"""MiniCPM-V 4.7 preprocessing (transformers ``MiniCPMV4_7Processor`` with ``MiniCPMV4_6ImageProcessor`` /
``MiniCPMV4_6VideoProcessor``).

An image is resized to a multiple of ``patch_size * merge`` around ``scale_resolution``² and, when larger, also cut
into a grid of slices. Each crop becomes ``<image>`` (or ``<slice>``) + ``<|image_pad|>`` x ``h * w / 16`` (``/ 4``
in ``4x`` downsample mode) + ``</image>`` (``</slice>``), slice rows joined by newlines, the image prefixed with
``<image_id>i</image_id>``; a video frame is the same with ``<|video_pad|>`` and no id. The encoder takes one crop per
call with its nearest-bucket position ids, window-attention order and merge order. Positions are the canvas M-RoPE
of ``MiniCPMV4_7Model.get_rope_index``: a thumbnail stretched over its slices, markers pinned to the canvas edges.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.preprocess.base import Preprocessor, iterate, runs
from src.engine.openvino.vlm.preprocess.media import PixelConfig, Video, resize
from src.engine.openvino.vlm.preprocess.prepared import PreparedPrompt, VisionJob


# ------------------------------------------------------------------------------------------------- shared math
def ensure_divide(length: float, divisor: int) -> int:
    return max(round(length / divisor) * divisor, divisor)


def torch_arange_f32(start: float, end: float, step: float) -> np.ndarray:
    """``torch.arange`` with float32 output: ``start + i * step`` evaluated in double, then cast."""
    count = max(0, math.ceil((end - start) / step))
    return (start + np.arange(count, dtype=np.float64) * step).astype(np.float32)


def nearest_position_ids(height: int, width: int, num_patches_per_side: int) -> np.ndarray:
    """Hugging Face ``get_vision_nearest_position_ids`` for one crop: flat indices into the position table."""
    boundaries = torch_arange_f32(1 / num_patches_per_side, 1.0, 1 / num_patches_per_side)
    h = np.arange(height, dtype=np.float32) / np.float32(height)
    w = np.arange(width, dtype=np.float32) / np.float32(width)
    bucket_h = np.searchsorted(boundaries, h, side="right")
    bucket_w = np.searchsorted(boundaries, w, side="right")
    return (bucket_h[:, None] * num_patches_per_side + bucket_w[None, :]).reshape(-1).astype(np.int64)


def window_index(height: int, width: int, kernel: int) -> np.ndarray:
    """Hugging Face ``get_vision_window_index`` (merge 1, patch 1): raster ids grouped by ``kernel``² windows."""
    pad_h = kernel - height % kernel
    pad_w = kernel - width % kernel
    padded = np.full((height + pad_h, width + pad_w), -100, dtype=np.int64)
    padded[:height, :width] = np.arange(height * width).reshape(height, width)
    windows = padded.reshape((height + pad_h) // kernel, kernel, (width + pad_w) // kernel, kernel).transpose(0, 2, 1, 3).reshape(-1)
    return windows[windows != -100]


def grouping_index(height: int, width: int, kernel: int) -> np.ndarray:
    """Raster ids of a ``height`` x ``width`` grid grouped row-major into ``kernel``² blocks."""
    if height % kernel or width % kernel:
        raise VisionInputError(f"Crop grid {height}x{width} is not divisible by the merge kernel {kernel}")
    return np.arange(height * width).reshape(height // kernel, kernel, width // kernel, kernel).transpose(0, 2, 1, 3).reshape(-1)


def patchify_crop(chw: np.ndarray, patch: int) -> np.ndarray:
    """[C, H, W] -> NaViT layout [C, patch, H * W / patch] (patch rows, then patches row-major, then patch columns)."""
    c, h, w = chw.shape
    return np.ascontiguousarray(chw.reshape(c, h // patch, patch, w // patch, patch).transpose(0, 2, 1, 3, 4).reshape(c, patch, -1))


# ------------------------------------------------------------------------------------------------- slicing
class Slicer:
    """``MiniCPMV4_6ImageProcessor`` / ``MiniCPMV4_6VideoProcessor`` slicing. Sizes are (height, width)."""

    def __init__(self, config: Dict[str, Any]):
        self.pixels = PixelConfig.from_dict(config)
        self.max_slice_nums = int(self.pixels.get("max_slice_nums", 9))
        self.scale_resolution = int(self.pixels.get("scale_resolution", 448))
        self.patch = int(self.pixels.get("patch_size", 14))
        self.slice_mode = bool(self.pixels.get("slice_mode", True))
        self.downsample_mode = str(self.pixels.get("downsample_mode", "16x"))
        self.use_image_id = bool(self.pixels.get("use_image_id", True))
        self.stack_frames = int(self.pixels.get("stack_frames", 1))
        self.token_divisor = 4 if self.downsample_mode == "4x" else 16
        self.merge_factor = 2 if self.downsample_mode == "4x" else 4

    def find_best_resize(self, size: Tuple[float, float], resolution: int, allow_upscale: bool) -> Tuple[int, int]:
        height, width = size
        if height * width > resolution * resolution or allow_upscale:
            aspect = width / height
            height = int(resolution / math.sqrt(aspect))
            width = int(height * aspect)
        unit = self.patch * self.merge_factor
        return ensure_divide(height, unit), ensure_divide(width, unit)

    def refine_size(self, size: Tuple[int, int], grid: Sequence[int]) -> Tuple[int, int]:
        height, width = size
        grid_y, grid_x = grid
        h, w = self.find_best_resize(
            (ensure_divide(height, grid_y) / grid_y, ensure_divide(width, grid_x) / grid_x), self.scale_resolution, allow_upscale=True
        )
        return h * grid_y, w * grid_x

    def sliced_grid(self, size: Tuple[int, int]) -> Optional[List[int]]:
        height, width = size
        log_ratio = math.log(width / height)
        multiple = min(math.ceil(width * height / self.scale_resolution**2), self.max_slice_nums)
        if multiple <= 1:
            return None
        best, error = [1, 1], float("inf")
        for count in (multiple - 1, multiple, multiple + 1):
            if count == 1 or count > self.max_slice_nums:
                continue
            for rows in range(1, count + 1):
                if count % rows == 0:
                    cols = count // rows
                    e = abs(log_ratio - math.log(cols / rows))
                    if e < error:
                        best, error = [rows, cols], e
                    elif e == error and rows > best[0]:
                        best = [rows, cols]
        return best

    def crops(self, image: np.ndarray) -> Tuple[List[np.ndarray], List[int]]:
        """``uint8`` HWC -> (crops as ``uint8`` HWC: source first, then slices row-major; grid [rows, cols] or [0, 0])."""
        size = image.shape[:2]
        grid = self.sliced_grid(size) if self.slice_mode else None
        if self.pixels.do_resize:
            h, w = self.find_best_resize(size, self.scale_resolution, allow_upscale=grid is None)
            out = [resize(image, h, w, self.pixels.resample)]
        else:
            out = [image]
        if grid is None:
            return out, [0, 0]
        refine = image
        if self.pixels.do_resize:
            refine = resize(image, *self.refine_size(size, grid), self.pixels.resample)
        rows, cols = grid
        ph, pw = refine.shape[0] // rows, refine.shape[1] // cols
        slices = [refine[i : i + ph, j : j + pw] for i in range(0, refine.shape[0], ph) for j in range(0, refine.shape[1], pw)]
        return out + slices, grid

    def process(self, crop: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        chw = self.pixels.pixels(crop)
        return patchify_crop(chw, self.patch), (chw.shape[1] // self.patch, chw.shape[2] // self.patch)


# ------------------------------------------------------------------------------------------------- preprocessor
class MiniCPMV4_7Preprocessor(Preprocessor):

    def setup(self) -> None:
        self.image = Slicer(self.image_config)
        self.video = Slicer({**self.image_config, **self.video_config})
        vision = self.vision_config
        self.num_patches_per_side = int(vision.get("image_size", 980)) // int(vision.get("patch_size", 14))
        window = vision.get("window_kernel_size") or [2, 2]
        merge = self.config.get("merge_kernel_size") or [2, 2]
        self.window_kernel = int(window[0] if isinstance(window, (list, tuple)) else window)
        self.merge_kernel = int(merge[0] if isinstance(merge, (list, tuple)) else merge)
        c = self.config
        self.markers = (c.get("slice_start_id"), c.get("slice_end_id"), c.get("image_start_id"), c.get("image_end_id"), c.get("newline_id"))
        self.merge_factor = 2 if c.get("downsample_mode", self.image.downsample_mode) == "4x" else 4

    # ------------------------------------------------------------------------ pixels
    def process_image(self, image: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, int]], List[int]]:
        crops, grid = self.image.crops(image)
        processed = [self.image.process(c) for c in crops]
        return [p for p, _ in processed], [s for _, s in processed], grid

    def process_video(self, video: Video) -> Tuple[List[np.ndarray], List[Tuple[int, int]], List[List[int]]]:
        if self.video.stack_frames > 1:
            raise VisionInputError("Stacked sub-second frames are not supported; send the frames already sampled")
        values, sizes, grids = [], [], []
        for frame in video.frames:
            crops, grid = self.video.crops(frame)
            for crop in crops:
                v, s = self.video.process(crop)
                values.append(v)
                sizes.append(s)
            grids.append(grid)
        return values, sizes, grids

    # ------------------------------------------------------------------------ text
    def image_expansion(self, sizes: List[Tuple[int, int]], grid: List[int]) -> str:
        v, divisor = self.vocab, self.image.token_divisor
        counts = [h * w // divisor for h, w in sizes]
        out = v.IMAGE_START.text + v.IMAGE_PAD.text * counts[0] + v.IMAGE_END.text
        rows, cols = grid
        if self.image.slice_mode and rows > 0 and cols > 0:
            if len(counts) - 1 != rows * cols:
                raise VisionInputError(f"{len(counts) - 1} slices for a {rows}x{cols} grid")
            lines = [
                "".join(v.SLICE_START.text + v.IMAGE_PAD.text * n + v.SLICE_END.text for n in counts[1 + r * cols : 1 + (r + 1) * cols])
                for r in range(rows)
            ]
            out += "\n".join(lines)
        return out

    def video_expansion(self, sizes: List[Tuple[int, int]], grids: List[List[int]]) -> str:
        v, divisor = self.vocab, self.video.token_divisor
        video_pad = v.VIDEO_PAD.text
        out, offset = "", 0
        for rows, cols in grids:
            count = 1 + rows * cols
            frame = [h * w // divisor for h, w in sizes[offset : offset + count]]
            offset += count
            piece = v.IMAGE_START.text + video_pad * frame[0] + v.IMAGE_END.text
            if self.video.slice_mode and rows > 0 and cols > 0:
                per_slice = frame[1] if len(frame) > 1 else 0
                slice_piece = v.SLICE_START.text + video_pad * per_slice + v.SLICE_END.text
                piece += "\n".join(slice_piece * cols for _ in range(rows))
            out += piece
        return out

    def with_ids(self, expansions: List[str], enabled: bool) -> List[str]:
        if not enabled:
            return expansions
        v = self.vocab
        return [f"{v.IMAGE_ID_START.text}{i}{v.IMAGE_ID_END.text}" + e for i, e in enumerate(expansions)]

    def expand(self, text: str, images: List[np.ndarray], videos: List[Video]) -> Tuple[str, Dict[str, Any]]:
        features: Dict[str, Any] = {}
        replacements: Dict[str, Any] = {}
        image_pad, video_pad = self.vocab.IMAGE_PAD.text, self.vocab.VIDEO_PAD.text
        if images:
            values, sizes, grids, counts, expansions = [], [], [], [], []
            for image in images:
                v, s, g = self.process_image(image)
                values.extend(v)
                sizes.extend(s)
                grids.append(g)
                counts.append(len(v))
                expansions.append(self.image_expansion(s, g))
            features.update(
                pixel_values=np.concatenate(values, axis=-1)[None],
                target_sizes=np.asarray(sizes, dtype=np.int64).reshape(-1, 2),
                grids=grids,
                num_patches_per_image=counts,
            )
            replacements[image_pad] = iterate(self.with_ids(expansions, self.image.use_image_id), "image")
        if videos:
            values, sizes, grids, frames, expansions = [], [], [], [], []
            for video in videos:
                v, s, g = self.process_video(video)
                values.extend(v)
                sizes.extend(s)
                grids.extend(g)
                frames.append(len(video))
                expansions.append(self.video_expansion(s, g))
            features.update(
                pixel_values_videos=np.concatenate(values, axis=-1)[None],
                target_sizes_videos=np.asarray(sizes, dtype=np.int64).reshape(-1, 2),
                grids_videos=np.asarray(grids, dtype=np.int64).reshape(-1, 2),
                num_frames_per_video=frames,
            )
            # Video frames take no ``<image_id>`` (``MiniCPMV4_7Processor``).
            replacements[video_pad] = iterate(expansions, "video")
        text, counts = self.replace_unmarked(text, replacements)
        self.expect_counts(counts.get(image_pad, 0), len(images), "image")
        self.expect_counts(counts.get(video_pad, 0), len(videos), "video")
        return text, features

    # ------------------------------------------------------------------------ plan
    def crop_inputs(self, pixels: np.ndarray, height: int, width: int, has_window: bool) -> Dict[str, np.ndarray]:
        merge_h, merge_w = (height // self.window_kernel, width // self.window_kernel) if has_window else (height, width)
        inputs = {
            "pixel_values": np.ascontiguousarray(pixels),
            "position_ids": nearest_position_ids(height, width, self.num_patches_per_side),
            "merge_index": grouping_index(merge_h, merge_w, self.merge_kernel),
        }
        if has_window:
            inputs["window_index"] = window_index(height, width, self.window_kernel)
        return inputs

    def crop_jobs(self, ids: np.ndarray, token: str, pixels: Any, sizes: np.ndarray, slicer: Slicer, modality: str) -> List[VisionJob]:
        spans = runs(ids == int(self.vocab[token]))
        if len(spans) != len(sizes):
            raise VisionInputError(f"The prompt holds {len(spans)} {modality} runs for {len(sizes)} crops")
        pixels = np.asarray(pixels, dtype=np.float32)
        has_window = slicer.downsample_mode != "4x"
        jobs, offset = [], 0
        for (start, end), (h, w) in zip(spans, sizes):
            span = int(h * w) * slicer.patch
            if end - start != int(h * w) // slicer.token_divisor:
                raise VisionInputError(f"A {modality} run holds {end - start} tokens, its crop makes {int(h * w) // slicer.token_divisor}")
            crop = pixels[..., offset : offset + span].reshape(1, 3, slicer.patch, span)
            jobs.append(VisionJob(self.crop_inputs(crop, int(h), int(w), has_window), np.arange(start, end), modality))
            offset += span
        if offset != pixels.shape[-1]:
            raise VisionInputError("pixel values hold more patches than the crop sizes")
        return jobs

    def plan(self, ids: np.ndarray, features: Dict[str, Any]) -> PreparedPrompt:
        jobs: List[VisionJob] = []
        image_sizes = np.asarray(features.get("target_sizes", np.zeros((0, 2))), dtype=np.int64).reshape(-1, 2)
        video_sizes = np.asarray(features.get("target_sizes_videos", np.zeros((0, 2))), dtype=np.int64).reshape(-1, 2)
        if image_sizes.size or self.positions_of(ids, "IMAGE_PAD").size:
            jobs += self.crop_jobs(ids, "IMAGE_PAD", features.get("pixel_values", np.zeros((1, 3, 1, 0))), image_sizes, self.image, "image")
        if video_sizes.size or self.positions_of(ids, "VIDEO_PAD").size:
            jobs += self.crop_jobs(ids, "VIDEO_PAD", features.get("pixel_values_videos", np.zeros((1, 3, 1, 0))), video_sizes, self.video, "video")
        positions, offsets = self.positions(ids, image_sizes, video_sizes)
        return PreparedPrompt(ids, positions, offsets, jobs, features=features)

    def positions(self, ids: np.ndarray, image_sizes: np.ndarray, video_sizes: np.ndarray) -> Tuple[np.ndarray, Any]:
        if not image_sizes.size and not video_sizes.size:
            return self.text_positions(ids.shape[0]), np.zeros(self.position_rows, dtype=np.int64)
        pos, delta = canvas_positions(
            ids, int(self.vocab.IMAGE_PAD), int(self.vocab.VIDEO_PAD), self.markers, image_sizes, video_sizes, self.merge_factor
        )
        return pos, np.full(self.position_rows, delta, dtype=np.int64)


# ------------------------------------------------------------------------------------------------- canvas M-RoPE
def _frame_end(last_crop_end: int, ids: List[int], markers: tuple, limit: int) -> int:
    end = last_crop_end
    while end < limit and ids[end] in markers:
        end += 1
    return end


def _groups(ids: List[int], types: List[int], markers: tuple):
    slice_start = markers[0]
    groups: List[Tuple[int, list]] = []
    open_slices: Optional[list] = None
    previous_end = 0
    for modality, run in itertools.groupby(enumerate(types), lambda item: item[1]):
        if modality == 0:
            continue
        run = list(run)
        crop = (run[0][0], run[-1][0] + 1)
        if open_slices is not None and ids[crop[0] - 1] == slice_start:
            open_slices.append(crop)
        else:
            open_slices = []
            frame = (modality, crop[0], crop[1], open_slices)
            gap = ids[previous_end : crop[0] - 1]
            if groups and all(t in markers for t in gap):
                groups[-1][1].append(frame)
            else:
                groups.append((crop[0] - 1, [frame]))
        previous_end = crop[1]
    out = []
    for start, frames in groups:
        frames = [(m, ts, te, _frame_end(sl[-1][1] if sl else te, ids, markers, len(ids)), sl) for m, ts, te, sl in frames]
        out.append((start, frames[-1][3], frames))
    return out


def _grid_positions(origin: int, size, merge: int, canvas_h: int = 0, canvas_w: int = 0, h_off: int = 0, w_off: int = 0) -> np.ndarray:
    gh, gw = int(size[0]) // merge, int(size[1]) // merge
    canvas_h, canvas_w = canvas_h or gh, canvas_w or gw

    def linspace(stop: int, n: int) -> np.ndarray:  # torch.linspace(...).round(): float32, half-to-even
        if n == 1:
            return np.zeros(1, dtype=np.int64)
        step = np.float32(stop) / np.float32(n - 1)
        i = np.arange(n)
        values = np.where(i < n // 2, i.astype(np.float32) * step, np.float32(stop) - step * (n - 1 - i).astype(np.float32))
        return np.round(values.astype(np.float32)).astype(np.int64)

    h = linspace(canvas_h - 1, gh) + h_off
    w = linspace(canvas_w - 1, gw) + w_off
    hh, ww = np.meshgrid(h, w, indexing="ij")
    return np.stack([np.zeros_like(hh), hh, ww]).reshape(3, -1) + origin


def canvas_positions(
    ids: np.ndarray, image_token: int, video_token: Optional[int], markers: tuple, image_sizes: np.ndarray, video_sizes: np.ndarray, merge: int
) -> Tuple[np.ndarray, int]:
    """``MiniCPMV4_7Model.get_rope_index`` for one sequence: positions [3, T] and the decode delta."""
    ids_list = ids.tolist()
    types = [1 if t == image_token else 2 if (video_token is not None and t == video_token) else 0 for t in ids_list]
    grids = {1: iter(np.asarray(image_sizes).tolist()), 2: iter(np.asarray(video_sizes).tolist())}
    n = len(ids_list)
    pos = np.broadcast_to(np.arange(n, dtype=np.int64), (3, n)).copy()
    current_pos = 0
    current_idx = 0
    try:
        for group_start, group_end, frames in _groups(ids_list, types, markers):
            if group_start > current_idx:
                pos[:, current_idx:group_start] = np.arange(group_start - current_idx) + current_pos
                current_pos += group_start - current_idx
            cursor = group_start
            for modality, thumb_start, thumb_end, frame_end, slices in frames:
                thumb = next(grids[modality])
                frame_start = thumb_start - 1
                if frame_start > cursor:
                    pos[:, cursor:frame_start] = np.arange(frame_start - cursor) + current_pos
                    current_pos += frame_start - cursor + 1
                frame_end = min(frame_end, group_end)
                origin = current_pos
                halo = max(origin - 1, 0)
                slice_h = slice_w = rows = cols = 0
                canvas_h, canvas_w = thumb[0] // merge, thumb[1] // merge
                first_slice = None
                if slices:
                    cols = len(slices)
                    for k in range(len(slices) - 1):
                        if slices[k + 1][0] - slices[k][1] > 2:
                            cols = k + 1
                            break
                    rows = len(slices) // cols if cols > 0 else 1
                    if rows * cols != len(slices):
                        rows, cols = 1, len(slices)
                    first_slice = next(grids[modality])
                    slice_h, slice_w = first_slice[0] // merge, first_slice[1] // merge
                    canvas_h, canvas_w = rows * slice_h, cols * slice_w
                pos[:, frame_start:frame_end] = origin
                pos[1:, frame_start] = halo
                if thumb_end < frame_end:
                    pos[1, thumb_end] = origin + canvas_h
                    pos[2, thumb_end] = origin + canvas_w
                pos[:, thumb_start:thumb_end] = _grid_positions(origin, thumb, merge, canvas_h, canvas_w)
                for k, (s_start, s_end) in enumerate(slices):
                    h_off = (k // cols) * slice_h
                    w_off = (k % cols) * slice_w
                    size = first_slice if k == 0 else next(grids[modality])
                    sh, sw = size[0] // merge, size[1] // merge
                    if s_start - 1 >= frame_start:
                        pos[1, s_start - 1] = origin + h_off
                        pos[2, s_start - 1] = origin + w_off
                    if s_end < frame_end:
                        pos[1, s_end] = origin + h_off + sh - 1
                        pos[2, s_end] = origin + w_off + sw - 1
                    pos[:, s_start:s_end] = _grid_positions(origin, size, merge, h_off=h_off, w_off=w_off)
                for k in range(len(slices) - 1):
                    gap_start, gap_end = slices[k][1], slices[k + 1][0]
                    if gap_end - gap_start <= 2:
                        continue
                    boundary_h = (k // cols + 1) * slice_h - 1
                    for idx in range(gap_start + 1, gap_end - 1):
                        pos[1, idx] = origin + boundary_h
                        pos[2, idx] = origin + cols * slice_w
                current_pos = origin + max(canvas_h, canvas_w) + 1
                cursor = frame_end
            if cursor < group_end:
                pos[:, cursor:group_end] = np.arange(group_end - cursor) + current_pos
                current_pos += group_end - cursor
            current_idx = group_end
    except StopIteration:
        raise VisionInputError("The prompt holds more image / video crops than there are crops") from None
    if current_idx < n:
        pos[:, current_idx:n] = np.arange(n - current_idx) + current_pos
    return pos, int(pos.max()) + 1 - n
