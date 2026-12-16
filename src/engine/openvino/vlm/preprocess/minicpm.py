"""MiniCPM-V preprocessing.

Classic MiniCPM-V 2.x / 4.5 and MiniCPM-o 2.x (``minicpmv`` / ``minicpmo``; the checkpoints' remote
``MiniCPMVImageProcessor`` + ``MiniCPMVProcessor``)
    An image is resized to a multiple of the patch size around ``scale_resolution``² and, when larger, also cut into a
    grid of slices. The chat template writes ``(<image>./</image>)`` per image; each becomes
    ``<image_id>i</image_id><image><unk> x query_num</image>`` plus one ``<slice>...</slice>`` per slice (rows joined by
    newlines). The vision encoder runs on all crops as one padded batch and the resampler turns each crop into
    ``query_num`` tokens with host-computed 2-D sin-cos keys. From 4.5, a video is its frames as unsliced images grouped
    six at a time: a group shares one placeholder and one resampler row whose keys are its frames' patches with a 1-D
    temporal sin-cos added (the 3-D resampler).

MiniCPM-V 4.6 / MiniCPM-OCR / MiniCPM-V 4.7 (native transformers processors)
    Same slicing with ``<|image_pad|>`` / ``<|video_pad|>`` runs (``h * w / 16`` tokens per crop, ``/ 4`` in ``4x``
    mode). The encoder takes one crop per call with its nearest-bucket position ids, window-attention order and merge
    order. Positions are 1-D (4.6), three equal rows (OCR) or the canvas M-RoPE of ``MiniCPMV4_7Model.get_rope_index``
    (4.7).
"""

from __future__ import annotations

import itertools
import math
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from PIL import Image

from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.preprocess.base import Preprocessor, first_int, iterate, read_json, runs
from src.engine.openvino.vlm.preprocess.media import BICUBIC, PixelConfig, Video, resize, to_rgb
from src.engine.openvino.vlm.preprocess.prepared import ENCODER_VISION, ENCODER_VISION_RESAMPLER, PreparedPrompt, VisionJob
from src.engine.openvino.vlm.text.chat_template import MARK_START, RenderedPrompt
from src.engine.openvino.vlm.text.roles import RoleSpec, TokenRole

IMAGE_TAG = "(<image>./</image>)"
# Internal marker for a video in classic prompts; expanded into one image tag per frame.
VIDEO_TAG = "(<video>./</video>)"
# Media slots ``template_messages`` writes into user content. The template marks control tokens in user text, so the
# tags themselves would come out marked (and never expand); these private-use characters stand in until ``expand``.
IMAGE_SLOT = "\U000f0002"
VIDEO_SLOT = "\U000f0003"
# MiniCPM-V 4.5 folds up to this many consecutive frames into one set of resampler queries.
TEMPORAL_GROUP = 6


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


def classic_position_ids(sizes: np.ndarray, max_patches: int, num_patches_per_side: int) -> np.ndarray:
    """optimum-intel ``_prepare_vis_position_ids`` (classic NaViT): bucketized ids for the valid patches, 0 elsewhere."""
    n = num_patches_per_side
    boundaries = torch_arange_f32(1 / n, 1.0, 1 / n)
    out = np.zeros((len(sizes), max_patches), dtype=np.int64)
    for i, (h, w) in enumerate(sizes):
        fh = torch_arange_f32(0, 1 - 1e-6, float(np.float32(1 / np.float32(h))))
        fw = torch_arange_f32(0, 1 - 1e-6, float(np.float32(1 / np.float32(w))))
        ids = (np.searchsorted(boundaries, fh, side="right")[:, None] * n + np.searchsorted(boundaries, fw, side="right")).reshape(-1)
        out[i, : ids.shape[0]] = ids
    return out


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


def sincos_1d(embed_dim: int, positions: np.ndarray) -> np.ndarray:
    omega = np.arange(embed_dim // 2, dtype=np.float32) / np.float32(embed_dim / 2.0)
    omega = 1.0 / 10000**omega
    out = np.einsum("...,d->...d", positions.astype(np.float32), omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=-1)


def sincos_2d(embed_dim: int, height: int, width: int) -> np.ndarray:
    """[height, width, embed_dim]: first half encodes the column, second half the row (MiniCPM resampler)."""
    grid_w, grid_h = np.meshgrid(np.arange(width, dtype=np.float32), np.arange(height, dtype=np.float32))
    return np.concatenate([sincos_1d(embed_dim // 2, grid_w), sincos_1d(embed_dim // 2, grid_h)], axis=-1).astype(np.float32)


def patchify_crop(chw: np.ndarray, patch: int) -> np.ndarray:
    """[C, H, W] -> NaViT layout [C, patch, H * W / patch] (patch rows, then patches row-major, then patch columns)."""
    c, h, w = chw.shape
    return np.ascontiguousarray(chw.reshape(c, h // patch, patch, w // patch, patch).transpose(0, 2, 1, 3, 4).reshape(c, patch, -1))


# ================================================================================================= classic
class ClassicSlicer:
    """The remote ``MiniCPMVImageProcessor``: sizes are (width, height), slices are PIL crops."""

    def __init__(self, config: Dict[str, Any]):
        self.max_slice_nums = int(config.get("max_slice_nums", 9))
        self.scale_resolution = int(config.get("scale_resolution", 448))
        self.patch = int(config.get("patch_size", 14))
        self.slice_mode = bool(config.get("slice_mode", True))
        self.use_image_id = bool(config.get("use_image_id", False))
        self.query_num = int(config.get("image_feature_size", 64))
        self.mean = np.asarray(config.get("norm_mean", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.std = np.asarray(config.get("norm_std", [0.5, 0.5, 0.5]), dtype=np.float32)
        self.tokens = {
            "im_start": config.get("im_start", "<image>"),
            "im_end": config.get("im_end", "</image>"),
            "slice_start": config.get("slice_start", "<slice>"),
            "slice_end": config.get("slice_end", "</slice>"),
            "unk": config.get("unk", "<unk>"),
            "id_start": config.get("im_id_start", "<image_id>"),
            "id_end": config.get("im_id_end", "</image_id>"),
        }

    def find_best_resize(self, size: Tuple[float, float], allow_upscale: bool = False) -> Tuple[int, int]:
        width, height = size
        if width * height > self.scale_resolution**2 or allow_upscale:
            r = width / height
            height = int(self.scale_resolution / math.sqrt(r))
            width = int(height * r)
        return ensure_divide(width, self.patch), ensure_divide(height, self.patch)

    def refine_size(self, size: Tuple[int, int], grid: Sequence[int]) -> Tuple[int, int]:
        width, height = size
        grid_x, grid_y = grid
        best = self.find_best_resize((ensure_divide(width, grid_x) / grid_x, ensure_divide(height, grid_y) / grid_y), allow_upscale=True)
        return best[0] * grid_x, best[1] * grid_y

    def sliced_grid(self, size: Tuple[int, int], max_slice_nums: int) -> Optional[List[int]]:
        width, height = size
        log_ratio = math.log(width / height)
        multiple = min(math.ceil(width * height / self.scale_resolution**2), max_slice_nums)
        if multiple <= 1:
            return None
        candidates = []
        for count in (multiple - 1, multiple, multiple + 1):
            if count == 1 or count > max_slice_nums:
                continue
            candidates.extend([m, count // m] for m in range(1, count + 1) if count % m == 0)
        best, error = [1, 1], float("inf")
        for grid in candidates:
            e = abs(log_ratio - math.log(grid[0] / grid[1]))
            if e < error:
                best, error = grid, e
        return best

    def crops(self, image: Image.Image, max_slice_nums: int) -> List[Image.Image]:
        if not self.slice_mode:
            return [image]
        grid = self.sliced_grid(image.size, max_slice_nums)
        if grid is None:
            return [image.resize(self.find_best_resize(image.size, allow_upscale=True), resample=Image.Resampling.BICUBIC)]
        source = image.copy().resize(self.find_best_resize(image.size), resample=Image.Resampling.BICUBIC)
        refine = image.resize(self.refine_size(image.size, grid), resample=Image.Resampling.BICUBIC)
        width, height = refine.size
        step_x, step_y = int(width / grid[0]), int(height / grid[1])
        out = [source]
        for top in range(0, height, step_y):
            for left in range(0, width, step_x):
                out.append(refine.crop((left, top, left + step_x, top + step_y)))
        return out

    def pixels(self, crop: Image.Image) -> np.ndarray:
        hwc = np.asarray(crop, dtype=np.float32) / 255
        hwc = (hwc - self.mean) / self.std
        return patchify_crop(np.ascontiguousarray(hwc.transpose(2, 0, 1)), self.patch)

    def placeholder(self, size: Tuple[int, int], index: int, max_slice_nums: int, use_image_id: bool) -> str:
        t = self.tokens
        out = t["im_start"] + t["unk"] * self.query_num + t["im_end"]
        if use_image_id:
            out = f"{t['id_start']}{index}{t['id_end']}" + out
        if self.slice_mode:
            grid = self.sliced_grid(size, max_slice_nums)
            if grid is not None:
                piece = t["slice_start"] + t["unk"] * self.query_num + t["slice_end"]
                out += "\n".join(piece * grid[0] for _ in range(grid[1]))
        return out


class ClassicMiniCPMPreprocessor(Preprocessor):
    model_types = ("minicpmv", "minicpmo")
    encoders = (ENCODER_VISION_RESAMPLER,)
    role_specs = (
        RoleSpec.of(TokenRole.IMAGE_START, "<image>"),
        RoleSpec.of(TokenRole.IMAGE_END, "</image>"),
        RoleSpec.of(TokenRole.SLICE_START, "<slice>"),
        RoleSpec.of(TokenRole.SLICE_END, "</slice>"),
        RoleSpec.of(TokenRole.IMAGE_ID_START, "<image_id>", required=False),
        RoleSpec.of(TokenRole.IMAGE_ID_END, "</image_id>", required=False),
        RoleSpec.of(TokenRole.UNK, "<unk>"),
    )
    media_roles = (TokenRole.IMAGE_START, TokenRole.SLICE_START)

    def setup(self) -> None:
        image_config = self.image_config or read_json(self.model_dir / "preprocessor_config.json")
        self.slicer = ClassicSlicer(image_config)
        self.version = float(self.config.get("version", image_config.get("version", 2.6)) or 2.6)
        vision = self.vision_config
        self.patch = int(vision.get("patch_size", self.config.get("patch_size", 14)))
        image_size = int(vision.get("image_size", self.config.get("image_size", 448)))
        self.num_patches_per_side = image_size // int(self.config.get("patch_size", self.patch))
        self.embed_dim = int(self.text_config.get("hidden_size", self.config.get("hidden_size")))
        self.add_bos = self.version <= 2.5 and bool(self.tokenizer.config.get("add_bos_token", False))

    def convert_image(self, image: Any) -> np.ndarray:
        # The remote processor drops alpha with ``convert("RGB")`` instead of compositing it.
        return np.array(image.convert("RGB")) if isinstance(image, Image.Image) else to_rgb(image)

    def prepare(self, text: str, images: Sequence[Any] = (), videos: Sequence[Any] = ()) -> PreparedPrompt:
        images = [self.convert_image(image) for image in images]
        return super().prepare(text, images, videos)

    def template_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Content lists flatten like MiniCPM-V's ``chat()``: media become tag lines joined to the text by newlines."""
        flat = []
        for message in messages:
            content = message.get("content")
            if isinstance(content, list):
                parts = []
                for item in content:
                    kind = item.get("type")
                    if kind == "image":
                        parts.append(IMAGE_SLOT)
                    elif kind == "video":
                        if self.version < 4.5:
                            raise VisionInputError(f"{self.config.get('model_type')} {self.version} does not take videos")
                        parts.append(VIDEO_SLOT)
                    elif kind == "text":
                        parts.append(item.get("text", ""))
                content = "\n".join(parts)
            flat.append({**message, "content": content})
        return flat

    def render(self, messages, tools=None, add_generation_prompt: bool = True, **kwargs: Any) -> RenderedPrompt:
        """The slots become the media tags, unmarked: template-written, so ``expand`` replaces them."""
        rendered = super().render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)
        return RenderedPrompt(rendered.text.replace(IMAGE_SLOT, IMAGE_TAG).replace(VIDEO_SLOT, VIDEO_TAG))

    def expand(self, text: str, images: List[np.ndarray], videos: List[Video]) -> Tuple[str, Dict[str, Any]]:
        if not images and not videos:
            return text, {}
        tag_re = re.compile(f"(?<!{MARK_START})({re.escape(IMAGE_TAG)}|{re.escape(VIDEO_TAG)})")
        tags = tag_re.findall(text)
        self.expect_counts(tags.count(IMAGE_TAG), len(images), "image")
        self.expect_counts(tags.count(VIDEO_TAG), len(videos), "video")
        max_slice_nums, use_image_id = self.slicer.max_slice_nums, self.slicer.use_image_id
        visual: List[np.ndarray] = []
        temporal_ids: Optional[List[List[int]]] = None
        if videos:
            if self.version < 4.5:
                raise VisionInputError(f"{self.config.get('model_type')} {self.version} does not take videos")
            # MiniCPM-V 4.5 video recipe: frames are unsliced images grouped six per temporal id run; a still image is
            # its own group with id -1.
            max_slice_nums, use_image_id = 1, False
            temporal_ids = []
            image_iter, video_iter = iter(images), iter(videos)
            for tag in tags:
                if tag == IMAGE_TAG:
                    visual.append(next(image_iter))
                    temporal_ids.append([-1])
                    continue
                frames = next(video_iter).frames
                visual.extend(frames)
                temporal_ids.extend(list(range(s, min(s + TEMPORAL_GROUP, len(frames)))) for s in range(0, len(frames), TEMPORAL_GROUP))
            frame_counts = iterate([len(v) for v in videos], "video")
            text = tag_re.sub(lambda m: IMAGE_TAG * frame_counts() if m.group(1) == VIDEO_TAG else m.group(1), text)
        else:
            visual = images
        # Crops, in the remote processor's order (temporal groups interleave their frames' crops).
        pil_images = [Image.fromarray(v) for v in visual]
        groups = [[-1]] * len(pil_images) if temporal_ids is None else temporal_ids
        crops: List[np.ndarray] = []
        sizes: List[Tuple[int, int]] = []
        skip: set = set()
        start = 0
        for group in groups:
            per_frame = [self.slicer.crops(f, max_slice_nums) for f in pil_images[start : start + len(group)]]
            for crop_index in range(len(per_frame[0])):
                for frame_crops in per_frame:
                    crop = frame_crops[crop_index]
                    crops.append(self.slicer.pixels(crop))
                    sizes.append((crop.size[1] // self.slicer.patch, crop.size[0] // self.slicer.patch))
            skip.update(range(start + 1, start + len(group)))
            start += len(group)
        # Placeholders: later frames of a temporal group share the first frame's.
        chunks = re.split(f"(?<!{MARK_START}){re.escape(IMAGE_TAG)}", text)
        final = ""
        for i, image in enumerate(pil_images):
            if i in skip:
                final += chunks[i].strip()
            else:
                final += chunks[i] + self.slicer.placeholder(image.size, i, max_slice_nums, use_image_id)
        final += chunks[-1]
        features: Dict[str, Any] = {"pixel_values": crops, "tgt_sizes": np.asarray(sizes, dtype=np.int64).reshape(-1, 2)}
        if temporal_ids is not None:
            features["temporal_ids"] = temporal_ids
        return final, features

    def image_bounds(self, ids: np.ndarray) -> np.ndarray:
        starts = np.flatnonzero((ids == self.roles.id(TokenRole.IMAGE_START)) | (ids == self.roles.id(TokenRole.SLICE_START))) + 1
        ends = np.flatnonzero((ids == self.roles.id(TokenRole.IMAGE_END)) | (ids == self.roles.id(TokenRole.SLICE_END)))
        count = min(len(starts), len(ends))
        return np.stack([starts[:count], ends[:count]], axis=1) if count else np.zeros((0, 2), dtype=np.int64)

    def plan(self, ids: np.ndarray, features: Dict[str, Any]) -> PreparedPrompt:
        if self.add_bos:
            ids = np.concatenate([[self.tokenizer.special_id("bos_token")], ids]).astype(np.int64)
        bounds = self.image_bounds(ids)
        features["image_bound"] = bounds
        crops = features.get("pixel_values")
        if not crops:
            if bounds.size:
                raise VisionInputError("The prompt holds image spans but no image was given")
            return PreparedPrompt(ids, features=features)
        sizes = np.asarray(features["tgt_sizes"], dtype=np.int64).reshape(-1, 2)
        temporal_ids = features.get("temporal_ids") or [[-1]] * len(crops)
        if sum(len(g) for g in temporal_ids) != len(crops):
            raise VisionInputError("Temporal groups do not cover the crops")
        if bounds.shape[0] != len(temporal_ids):
            raise VisionInputError(f"The prompt holds {bounds.shape[0]} image spans for {len(temporal_ids)} resampled crops")
        targets = []
        for start, end in bounds:
            if end - start != self.slicer.query_num:
                raise VisionInputError(f"An image span holds {end - start} tokens, the resampler makes {self.slicer.query_num}")
            targets.append(np.arange(start, end))
        job = VisionJob(self.encoder_inputs(crops, sizes, temporal_ids), np.concatenate(targets), "image", ENCODER_VISION_RESAMPLER)
        return PreparedPrompt(ids, jobs=[job], features=features)

    def encoder_inputs(self, crops: List[np.ndarray], sizes: np.ndarray, temporal_ids: List[List[int]]) -> Dict[str, np.ndarray]:
        """The padded NaViT batch and the resampler's keys: ``feature_index`` maps each resampler row's keys to rows of
        the flattened vision output [crops * longest] (-1: zero padding)."""
        patches = sizes[:, 0] * sizes[:, 1]
        longest = int(patches.max())
        width = max(c.shape[-1] for c in crops)
        pixel_values = np.zeros((len(crops), 3, self.patch, width), dtype=np.float32)
        mask = np.zeros((len(crops), 1, longest), dtype=np.float32)
        for i, crop in enumerate(crops):
            pixel_values[i, :, :, : crop.shape[-1]] = crop
            mask[i, 0, : patches[i]] = 1.0
        rows = max(len(g) for g in temporal_ids) * longest
        feature_index = np.full((len(temporal_ids), rows), -1, dtype=np.int64)
        pos_embed = np.zeros((rows, len(temporal_ids), self.embed_dim), dtype=np.float32)
        padding = np.ones((len(temporal_ids), rows), dtype=bool)
        start = 0
        for g, group in enumerate(temporal_ids):
            group_ids = np.asarray(group, dtype=np.int64)
            temporal = sincos_1d(self.embed_dim, np.maximum(group_ids, 0)).astype(np.float32)
            temporal[group_ids < 0] = 0.0
            for k in range(len(group)):
                crop = start + k
                h, w = sizes[crop]
                row0 = k * longest
                feature_index[g, row0 : row0 + h * w] = crop * longest + np.arange(h * w)
                pos_embed[row0 : row0 + h * w, g] = sincos_2d(self.embed_dim, int(h), int(w)).reshape(h * w, -1) + temporal[k]
                padding[g, row0 : row0 + h * w] = False
            start += len(group)
        return {
            "pixel_values": pixel_values,
            "patch_attention_mask": mask,
            "position_ids": classic_position_ids(sizes, longest, self.num_patches_per_side),
            "feature_index": feature_index,
            "pos_embed": pos_embed,
            "key_padding_mask": padding,
        }


# ================================================================================================= native
SMALL_FONT_PX = 12.0
DENSE_GLYPHS_PER_KPX = 2.0
TINY_PIXELS = 6272
TINY_RESOLUTION = 84


def otsu_threshold(gray: np.ndarray) -> int:
    """OpenCV's ``THRESH_OTSU`` threshold of a ``uint8`` image (``getThreshVal_Otsu_8u``, step for step)."""
    hist = np.bincount(gray.reshape(-1), minlength=256).astype(np.float64)
    scale = 1.0 / gray.size
    mu = float(np.dot(np.arange(256), hist)) * scale
    q1 = mu1 = max_sigma = 0.0
    best = 0
    eps = float(np.finfo(np.float32).eps)
    for i in range(256):
        p = hist[i] * scale
        mu1 *= q1
        q1 += p
        q2 = 1.0 - q1
        if min(q1, q2) < eps or max(q1, q2) > 1.0 - eps:
            continue
        mu1 = (mu1 + i * p) / q1
        mu2 = (mu - q1 * mu1) / q2
        sigma = q1 * q2 * (mu1 - mu2) ** 2
        if sigma > max_sigma:
            max_sigma, best = sigma, i
    return best


def adaptive_upsize_resolution(image: np.ndarray, scale_resolution: int) -> Optional[int]:
    """MiniCPM-OCR ``adaptive_upsize_resolution`` for a ``uint8`` [H, W, C] image: ``scale_resolution`` for small dense
    text, ``TINY_RESOLUTION`` for tiny images, else ``None`` (keep native). Glyphs are the 8-connected components of the
    Otsu-binarized image."""
    from scipy import ndimage

    height, width = image.shape[:2]
    if height <= 0 or width <= 0:
        return None
    rgb = image.astype(np.int32)
    gray = ((rgb[..., 0] * 19595 + rgb[..., 1] * 38470 + rgb[..., 2] * 7471 + 32768) >> 16).astype(np.uint8)
    foreground = gray <= otsu_threshold(gray)
    if foreground.mean() > 0.5:
        foreground = ~foreground
    labels, count = ndimage.label(foreground, structure=np.ones((3, 3), dtype=bool))
    heights = []
    if count:
        areas = np.bincount(labels.reshape(-1), minlength=count + 1)
        for label, box in enumerate(ndimage.find_objects(labels), start=1):
            if box is None:
                continue
            h, w = box[0].stop - box[0].start, box[1].stop - box[1].start
            if areas[label] < 3 or h < 2 or w >= 0.9 * width or h >= 0.9 * height:
                continue
            heights.append(h)
    font_px = float(np.median(heights)) if heights else 0.0
    density = len(heights) * 1000.0 / (width * height)
    if 0 < font_px <= SMALL_FONT_PX and density >= DENSE_GLYPHS_PER_KPX:
        return scale_resolution
    if height * width < TINY_PIXELS:
        return TINY_RESOLUTION
    return None


class NativeSlicer:
    """``MiniCPMV4_6ImageProcessor`` / ``MiniCPMOcrImageProcessor`` / ``MiniCPMV4_6VideoProcessor`` slicing.
    Sizes are (height, width)."""

    def __init__(self, config: Dict[str, Any], default_downsample: str = "16x"):
        self.pixels = PixelConfig.from_dict(config)
        self.max_slice_nums = int(self.pixels.get("max_slice_nums", 9))
        self.scale_resolution = int(self.pixels.get("scale_resolution", 448))
        self.patch = int(self.pixels.get("patch_size", 14))
        self.slice_mode = bool(self.pixels.get("slice_mode", True))
        self.downsample_mode = str(self.pixels.get("downsample_mode", default_downsample))
        self.use_image_id = bool(self.pixels.get("use_image_id", True))
        self.small_image_upsize = str(self.pixels.get("small_image_upsize", "always"))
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

    def crops(self, image: np.ndarray, adaptive: bool = False) -> Tuple[List[np.ndarray], List[int]]:
        """``uint8`` HWC -> (crops as ``uint8`` HWC: source first, then slices row-major; grid [rows, cols] or [0, 0])."""
        size = image.shape[:2]
        grid = self.sliced_grid(size) if self.slice_mode else None
        resolution, upscale = self.scale_resolution, grid is None and self.small_image_upsize == "always"
        if adaptive and grid is None and self.small_image_upsize == "adaptive":
            chosen = adaptive_upsize_resolution(image, self.scale_resolution)
            resolution, upscale = chosen or self.scale_resolution, chosen is not None
        if self.pixels.do_resize:
            h, w = self.find_best_resize(size, resolution, upscale)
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
        if adaptive and self.small_image_upsize == "adaptive":
            slices = [self.tile_size(image, grid, k // cols, k % cols, tile) for k, tile in enumerate(slices)]
        return out + slices, grid

    def tile_size(self, image: np.ndarray, grid, row: int, col: int, base: np.ndarray) -> np.ndarray:
        """MiniCPM-OCR ``_resolve_tile_size``: a slice cell at its adaptive resolution when that costs fewer tokens."""
        height, width = image.shape[:2]
        rows, cols = grid
        cell = image[round(height * row / rows) : round(height * (row + 1) / rows), round(width * col / cols) : round(width * (col + 1) / cols)]
        ch, cw = cell.shape[:2]
        if ch < 1 or cw < 1 or ch * cw > self.scale_resolution**2:
            return base
        resolution = adaptive_upsize_resolution(cell, self.scale_resolution)
        if resolution == self.scale_resolution:
            return base
        th, tw = self.find_best_resize((ch, cw), resolution or self.scale_resolution, allow_upscale=resolution is not None)
        if th * tw >= base.shape[0] * base.shape[1]:
            return base
        if (th, tw) == (ch, cw):
            return cell
        return resize(np.ascontiguousarray(cell), th, tw, BICUBIC)

    def process(self, crop: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int]]:
        chw = self.pixels.pixels(crop)
        return patchify_crop(chw, self.patch), (chw.shape[1] // self.patch, chw.shape[2] // self.patch)


class NativeMiniCPMPreprocessor(Preprocessor):
    """MiniCPM-V 4.6 (1-D positions) and MiniCPM-OCR (three equal position rows)."""

    model_types = ("minicpmv4_6", "minicpm_ocr")
    encoders = (ENCODER_VISION,)
    role_specs = (
        RoleSpec.of(TokenRole.IMAGE_PAD, "<|image_pad|>"),
        RoleSpec.of(TokenRole.VIDEO_PAD, "<|video_pad|>", required=False),
        RoleSpec.of(TokenRole.IMAGE_START, "<image>"),
        RoleSpec.of(TokenRole.IMAGE_END, "</image>"),
        RoleSpec.of(TokenRole.SLICE_START, "<slice>"),
        RoleSpec.of(TokenRole.SLICE_END, "</slice>"),
        RoleSpec.of(TokenRole.IMAGE_ID_START, "<image_id>"),
        RoleSpec.of(TokenRole.IMAGE_ID_END, "</image_id>"),
    )
    role_config_keys = {TokenRole.IMAGE_PAD: "image_token_id", TokenRole.VIDEO_PAD: "video_token_id"}
    #: Whether videos get ``<image_id>`` prefixes too (4.7 drops them).
    video_ids = True

    def setup(self) -> None:
        default = "4x" if self.config.get("model_type") == "minicpm_ocr" else "16x"
        self.image = NativeSlicer(self.image_config, default)
        self.video = NativeSlicer({**self.image_config, **self.video_config}, default)
        self.position_rows = 0 if self.config.get("model_type") == "minicpmv4_6" else 3
        vision = self.vision_config
        self.num_patches_per_side = int(vision.get("image_size", 980)) // int(vision.get("patch_size", 14))
        window = vision.get("window_kernel_size") or [2, 2]
        merge = self.config.get("merge_kernel_size") or [2, 2]
        self.window_kernel = int(window[0] if isinstance(window, (list, tuple)) else window)
        self.merge_kernel = int(merge[0] if isinstance(merge, (list, tuple)) else merge)
        self.tokens = {role: self.roles.token(role) for role, _ in self.roles.items()}

    # ------------------------------------------------------------------------ pixels
    def process_image(self, image: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, int]], List[int]]:
        crops, grid = self.image.crops(image, adaptive=True)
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
        t, divisor = self.tokens, self.image.token_divisor
        counts = [h * w // divisor for h, w in sizes]
        out = t[TokenRole.IMAGE_START] + t[TokenRole.IMAGE_PAD] * counts[0] + t[TokenRole.IMAGE_END]
        rows, cols = grid
        if self.image.slice_mode and rows > 0 and cols > 0:
            if len(counts) - 1 != rows * cols:
                raise VisionInputError(f"{len(counts) - 1} slices for a {rows}x{cols} grid")
            lines = [
                "".join(t[TokenRole.SLICE_START] + t[TokenRole.IMAGE_PAD] * n + t[TokenRole.SLICE_END] for n in counts[1 + r * cols : 1 + (r + 1) * cols])
                for r in range(rows)
            ]
            out += "\n".join(lines)
        return out

    def video_expansion(self, sizes: List[Tuple[int, int]], grids: List[List[int]]) -> str:
        t, divisor = self.tokens, self.video.token_divisor
        video_pad = t[TokenRole.VIDEO_PAD]
        out, offset = "", 0
        for rows, cols in grids:
            count = 1 + rows * cols
            frame = [h * w // divisor for h, w in sizes[offset : offset + count]]
            offset += count
            piece = t[TokenRole.IMAGE_START] + video_pad * frame[0] + t[TokenRole.IMAGE_END]
            if self.video.slice_mode and rows > 0 and cols > 0:
                per_slice = frame[1] if len(frame) > 1 else 0
                slice_piece = t[TokenRole.SLICE_START] + video_pad * per_slice + t[TokenRole.SLICE_END]
                piece += "\n".join(slice_piece * cols for _ in range(rows))
            out += piece
        return out

    def with_ids(self, expansions: List[str], enabled: bool) -> List[str]:
        if not enabled:
            return expansions
        t = self.tokens
        return [f"{t[TokenRole.IMAGE_ID_START]}{i}{t[TokenRole.IMAGE_ID_END]}" + e for i, e in enumerate(expansions)]

    def expand(self, text: str, images: List[np.ndarray], videos: List[Video]) -> Tuple[str, Dict[str, Any]]:
        features: Dict[str, Any] = {}
        replacements: Dict[str, Any] = {}
        t = self.tokens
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
            replacements[t[TokenRole.IMAGE_PAD]] = iterate(self.with_ids(expansions, self.image.use_image_id), "image")
        if videos:
            if TokenRole.VIDEO_PAD not in self.roles:
                raise VisionInputError(f"{self.config.get('model_type')} has no video token; it does not take videos")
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
            replacements[t[TokenRole.VIDEO_PAD]] = iterate(self.with_ids(expansions, self.video.use_image_id and self.video_ids), "video")
        text, counts = self.replace_unmarked(text, replacements)
        self.expect_counts(counts.get(t[TokenRole.IMAGE_PAD], 0), len(images), "image")
        self.expect_counts(counts.get(t.get(TokenRole.VIDEO_PAD, ""), 0) if videos else 0, len(videos), "video")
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

    def crop_jobs(self, ids: np.ndarray, role: TokenRole, pixels: Any, sizes: np.ndarray, slicer: NativeSlicer, modality: str) -> List[VisionJob]:
        token_id = self.roles.get(role)
        spans = runs(ids == token_id) if token_id is not None else []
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
        if image_sizes.size or self.positions_of(ids, TokenRole.IMAGE_PAD).size:
            jobs += self.crop_jobs(ids, TokenRole.IMAGE_PAD, features.get("pixel_values", np.zeros((1, 3, 1, 0))), image_sizes, self.image, "image")
        if video_sizes.size or self.positions_of(ids, TokenRole.VIDEO_PAD).size:
            jobs += self.crop_jobs(ids, TokenRole.VIDEO_PAD, features.get("pixel_values_videos", np.zeros((1, 3, 1, 0))), video_sizes, self.video, "video")
        positions, offsets = self.positions(ids, image_sizes, video_sizes)
        return PreparedPrompt(ids, positions, offsets, jobs, features=features)

    def positions(self, ids: np.ndarray, image_sizes: np.ndarray, video_sizes: np.ndarray) -> Tuple[np.ndarray, Any]:
        return self.text_positions(ids.shape[0]), 0


class MiniCPMV4_7Preprocessor(NativeMiniCPMPreprocessor):
    """MiniCPM-V 4.7: canvas M-RoPE (a thumbnail stretched over its slices, markers pinned to the canvas edges)."""

    model_types = ("minicpmv4_7",)
    video_ids = False

    def setup(self) -> None:
        super().setup()
        self.position_rows = 3
        c = self.config
        self.markers = (c.get("slice_start_id"), c.get("slice_end_id"), c.get("image_start_id"), c.get("image_end_id"), c.get("newline_id"))
        self.merge_factor = 2 if c.get("downsample_mode", self.image.downsample_mode) == "4x" else 4

    def positions(self, ids: np.ndarray, image_sizes: np.ndarray, video_sizes: np.ndarray) -> Tuple[np.ndarray, Any]:
        if not image_sizes.size and not video_sizes.size:
            return self.text_positions(ids.shape[0]), np.zeros(3, dtype=np.int64)
        pos, delta = canvas_positions(
            ids, self.roles.id(TokenRole.IMAGE_PAD), self.roles.get(TokenRole.VIDEO_PAD), self.markers, image_sizes, video_sizes, self.merge_factor
        )
        return pos, np.full(3, delta, dtype=np.int64)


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
