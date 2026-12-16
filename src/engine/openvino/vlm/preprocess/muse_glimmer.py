"""Muse Glimmer preprocessing (Hugging Face ``MuseGlimmerImageProcessor`` / ``MuseGlimmerVideoProcessor`` /
``MuseGlimmerProcessor``).

Images are resized (Lanczos) to the patch grid closest to their aspect ratio within ``max_image_tokens`` merged
tokens and cut into raster-order patches laid out (temporal, channel, row, column). An image becomes
``<|image_start|>`` + ``<|patch|>`` x n + ``<|image_end|>``; a video, ``<|vid_start|>`` then per frame group its
``Time: t.ts`` stamp and ``<|video|>`` x n, separated by ``<|vid_frame_separator|>`` and closed by ``<|vid_end|>``.

The encoder takes one image, or one frame group, per call: the job's ``image_grid_thw`` lists one grid per call and
``pixel_values`` their patches back to back.
"""

from __future__ import annotations

import itertools
import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.preprocess.base import Preprocessor, iterate, split_positions
from src.engine.openvino.vlm.preprocess.media import LANCZOS, PixelConfig, Video, resize
from src.engine.openvino.vlm.preprocess.prepared import ENCODER_VISION, PreparedPrompt, VisionJob
from src.engine.openvino.vlm.text.roles import RoleSpec, TokenRole


def smart_resize(height: int, width: int, patch_size: int, max_tokens: int) -> Tuple[int, int]:
    ideal_h = height / patch_size
    ideal_w = width / patch_size
    ratio = ideal_w / ideal_h if ideal_h > 0 else 1.0
    if ideal_h * ideal_w > max_tokens:
        ideal_h = (max_tokens / ratio) ** 0.5
        ideal_w = ideal_h * ratio
    # Ties go to the first candidate in set order, exactly as upstream (int-tuple hashing is deterministic).
    candidates = list(set(itertools.product([math.floor(ideal_h), math.ceil(ideal_h)], [math.floor(ideal_w), math.ceil(ideal_w)])))
    candidates = [(h, w) for h, w in candidates if h >= 1 and w >= 1 and h * w <= max_tokens]
    if not candidates:
        candidates = [(max(1, round(ideal_h)), max(1, round(ideal_w)))]
    h, w = min(candidates, key=lambda grid: abs(grid[0] / grid[1] - height / width))
    return h * patch_size, w * patch_size


class MuseGlimmerPreprocessor(Preprocessor):
    model_types = ("muse_glimmer",)
    encoders = (ENCODER_VISION,)
    role_specs = (
        RoleSpec.of(TokenRole.IMAGE_PAD, "<|patch|>"),
        RoleSpec.of(TokenRole.VIDEO_PAD, "<|video|>"),
        RoleSpec.of(TokenRole.IMAGE_START, "<|image_start|>"),
        RoleSpec.of(TokenRole.IMAGE_END, "<|image_end|>"),
        RoleSpec.of(TokenRole.VIDEO_START, "<|vid_start|>"),
        RoleSpec.of(TokenRole.VIDEO_END, "<|vid_end|>"),
        RoleSpec.of(TokenRole.FRAME_SEPARATOR, "<|vid_frame_separator|>"),
    )
    role_config_keys = {TokenRole.IMAGE_PAD: "image_token_id", TokenRole.VIDEO_PAD: "video_token_id"}

    def setup(self) -> None:
        self.image = PixelConfig.from_dict(self.image_config, resample=LANCZOS)
        self.video = PixelConfig.from_dict(self.video_config or self.image_config, resample=LANCZOS)
        self.patch = int(self.image.get("patch_size", 14))
        self.merge = int(self.image.get("merge_size", 2))
        self.temporal = int(self.image.get("temporal_patch_size", 2))
        self.max_image_tokens = int(self.image.get("max_image_tokens", 4096))
        self.video_patch = int(self.video.get("patch_size", self.patch))
        self.video_merge = int(self.video.get("merge_size", self.merge))
        self.video_temporal = int(self.video.get("temporal_patch_size", self.temporal))
        self.max_frame_tokens = int(self.video.get("max_video_frame_tokens", 144))
        self.timestamp_format = str(self.video.get("frame_timestamp_format", "Time: {timestamp:.1f}s"))
        self.tokens = {role: self.roles.token(role) for role, _ in self.roles.items()}

    # ------------------------------------------------------------------------ pixels
    def image_patches(self, image: np.ndarray) -> Tuple[np.ndarray, Tuple[int, int, int]]:
        if self.image.do_resize:
            h, w = smart_resize(image.shape[0], image.shape[1], self.patch * self.merge, self.max_image_tokens)
            image = resize(image, h, w, self.image.resample)
        chw = self.image.pixels(image)
        c, h, w = chw.shape
        gh, gw = h // self.patch, w // self.patch
        patches = chw.reshape(c, gh, self.patch, gw, self.patch).transpose(1, 3, 0, 2, 4)  # gh, gw, C, P, P
        patches = np.broadcast_to(patches[:, :, None], (gh, gw, self.temporal, c, self.patch, self.patch))
        return np.ascontiguousarray(patches.reshape(gh * gw, -1)), (1, gh, gw)

    def video_patches(self, video: Video) -> Tuple[np.ndarray, Tuple[int, int, int]]:
        h, w = video.height, video.width
        if self.video.do_resize:
            h, w = smart_resize(h, w, self.video_patch * self.video_merge, self.max_frame_tokens)
        frames = np.stack([self.video.pixels(resize(f, h, w, self.video.resample)) for f in video.frames])
        if pad := -frames.shape[0] % self.video_temporal:
            frames = np.concatenate([frames, np.repeat(frames[-1:], pad, axis=0)])
        t, c, h, w = frames.shape
        gt, gh, gw = t // self.video_temporal, h // self.video_patch, w // self.video_patch
        patches = frames.reshape(gt, self.video_temporal, c, gh, self.video_patch, gw, self.video_patch).transpose(0, 3, 5, 1, 2, 4, 6)
        return np.ascontiguousarray(patches.reshape(gt * gh * gw, -1)), (gt, gh, gw)

    # ------------------------------------------------------------------------ text
    def video_expansion(self, grid, video: Video) -> str:
        groups, tokens = int(grid[0]), int(grid[1] * grid[2]) // self.video_merge**2
        stamps = list(video.timestamps[:: self.video_temporal])[:groups]
        while len(stamps) < groups:
            stamps.append(stamps[-1] if stamps else 0.0)
        t = self.tokens
        out = t[TokenRole.VIDEO_START]
        for g, stamp in enumerate(stamps):
            out += self.timestamp_format.format(timestamp=stamp) + t[TokenRole.VIDEO_PAD] * tokens
            out += t[TokenRole.FRAME_SEPARATOR] if g < groups - 1 else t[TokenRole.VIDEO_END]
        return out

    def expand(self, text: str, images: List[np.ndarray], videos: List[Video]) -> Tuple[str, Dict[str, Any]]:
        features: Dict[str, Any] = {}
        replacements: Dict[str, Any] = {}
        t = self.tokens
        if images:
            rows, grids = zip(*(self.image_patches(image) for image in images))
            features.update(pixel_values=np.concatenate(rows), image_grid_thw=np.asarray(grids, dtype=np.int64))
            replacements[t[TokenRole.IMAGE_PAD]] = iterate(
                [t[TokenRole.IMAGE_START] + t[TokenRole.IMAGE_PAD] * (int(np.prod(g)) // self.merge**2) + t[TokenRole.IMAGE_END] for g in grids], "image"
            )
        if videos:
            rows, grids = zip(*(self.video_patches(video) for video in videos))
            features.update(pixel_values_videos=np.concatenate(rows), video_grid_thw=np.asarray(grids, dtype=np.int64))
            replacements[t[TokenRole.VIDEO_PAD]] = iterate([self.video_expansion(g, v) for g, v in zip(grids, videos)], "video")
        text, counts = self.replace_unmarked(text, replacements)
        self.expect_counts(counts.get(t[TokenRole.IMAGE_PAD], 0), len(images), "image")
        self.expect_counts(counts.get(t[TokenRole.VIDEO_PAD], 0), len(videos), "video")
        return text, features

    # ------------------------------------------------------------------------ plan
    def plan(self, ids: np.ndarray, features: Dict[str, Any]) -> PreparedPrompt:
        """One job per encoder call: an image, or one temporal group of a video, with its own ``image_grid_thw``."""
        jobs: List[VisionJob] = []
        for role, pixels, grids_key, merge, split, modality in (
            (TokenRole.IMAGE_PAD, "pixel_values", "image_grid_thw", self.merge, False, "image"),
            (TokenRole.VIDEO_PAD, "pixel_values_videos", "video_grid_thw", self.video_merge, True, "video"),
        ):
            positions = self.positions_of(ids, role)
            if pixels not in features:
                if positions.size:
                    raise VisionInputError(f"The prompt holds {modality} placeholders but no {modality} was given")
                continue
            grids = np.asarray(features[grids_key], dtype=np.int64).reshape(-1, 3)
            calls = [(1, int(h), int(w)) for t, h, w in grids for _ in range(int(t))] if split else [tuple(int(v) for v in g) for g in grids]
            values = np.asarray(features[pixels], dtype=np.float32)
            if sum(int(np.prod(g)) for g in calls) != values.shape[0]:
                raise VisionInputError(f"{modality} pixel values hold {values.shape[0]} patches, the grids {sum(int(np.prod(g)) for g in calls)}")
            offset = 0
            for grid, targets in zip(calls, split_positions(positions, [int(np.prod(g)) // merge**2 for g in calls], modality)):
                count = int(np.prod(grid))
                jobs.append(VisionJob({"pixel_values": values[offset : offset + count], "image_grid_thw": np.asarray([grid], dtype=np.int64)}, targets, modality))
                offset += count
        return PreparedPrompt(ids, jobs=jobs, features=features)
