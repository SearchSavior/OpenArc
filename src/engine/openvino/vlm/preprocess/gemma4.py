"""Gemma 4 preprocessing (Hugging Face ``Gemma4ImageProcessor`` / ``Gemma4VideoProcessor`` / ``Gemma4Processor``).

An image (or video frame) is resized, keeping its aspect ratio, to the largest multiple of
``pooling_kernel_size * patch_size`` that fits ``max_soft_tokens * pooling_kernel_size²`` patches, cut into
``patch_size``² patches (row-major, channels last), padded to the patch budget (positions -1) and takes
``patches / pooling_kernel_size²`` soft tokens: ``<|image>`` + ``<|image|>`` x n + ``<image|>``. A video frame is
the same with ``<|video|>``, each preceded by its ``mm:ss`` timestamp.

Multimodal tokens are looked up in the embedding tables as the pad token, and ``token_type_ids`` mark image (1) and
video (2) tokens for the vision-bidirectional attention.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.preprocess.base import Preprocessor, first_int, iterate, split_positions
from src.engine.openvino.vlm.preprocess.media import PixelConfig, Video, resize
from src.engine.openvino.vlm.preprocess.prepared import ENCODER_VISION, PreparedPrompt, VisionJob
from src.engine.openvino.vlm.text.roles import RoleSpec, TokenRole

SUPPORTED_SOFT_TOKENS = (70, 140, 280, 560, 1120)
TOKEN_TYPE_IMAGE = 1
TOKEN_TYPE_VIDEO = 2


def aspect_ratio_preserving_size(height: int, width: int, patch_size: int, max_patches: int, pooling_kernel_size: int) -> Tuple[int, int]:
    target_px = max_patches * patch_size**2
    factor = math.sqrt(target_px / (height * width))
    side = pooling_kernel_size * patch_size
    target_height = int(math.floor(factor * height / side)) * side
    target_width = int(math.floor(factor * width / side)) * side
    if target_height == 0 and target_width == 0:
        raise VisionInputError(f"Cannot resize a {height}x{width} image to a multiple of {side}")
    max_side = (max_patches // pooling_kernel_size**2) * side
    if target_height == 0:
        target_height = side
        target_width = min(int(math.floor(width / height)) * side, max_side)
    elif target_width == 0:
        target_width = side
        target_height = min(int(math.floor(height / width)) * side, max_side)
    if target_height * target_width > target_px:
        raise VisionInputError(f"Resizing {height}x{width} to {target_height}x{target_width} exceeds {max_patches} patches")
    return target_height, target_width


class Gemma4Pixels:
    """Images or video frames -> padded patches, positions and soft-token counts."""

    def __init__(self, config: Dict[str, Any], default_soft_tokens: int):
        self.pixels = PixelConfig.from_dict(config)
        self.patch = int(self.pixels.get("patch_size", 16))
        self.pool = int(self.pixels.get("pooling_kernel_size", 3))
        self.soft_tokens = int(self.pixels.get("max_soft_tokens", default_soft_tokens))
        if self.soft_tokens not in SUPPORTED_SOFT_TOKENS:
            raise ValueError(f"max_soft_tokens must be one of {SUPPORTED_SOFT_TOKENS}, got {self.soft_tokens}")
        self.max_patches = self.soft_tokens * self.pool**2

    def target_size(self, height: int, width: int) -> Tuple[int, int]:
        if not self.pixels.do_resize:
            return height, width
        return aspect_ratio_preserving_size(height, width, self.patch, self.max_patches, self.pool)

    def __call__(self, frames: Sequence[np.ndarray], height: int, width: int) -> Tuple[np.ndarray, np.ndarray, int]:
        """Same-size ``uint8`` frames -> pixel_values [n, max_patches, P*P*C], positions [n, max_patches, 2], soft tokens."""
        values, positions = [], []
        soft = 0
        for frame in frames:
            chw = self.pixels.pixels(resize(frame, height, width, self.pixels.resample))
            c, h, w = chw.shape
            nh, nw = h // self.patch, w // self.patch
            patches = chw.reshape(c, nh, self.patch, nw, self.patch).transpose(1, 3, 2, 4, 0).reshape(nh * nw, -1)
            grid_x, grid_y = np.meshgrid(np.arange(nw), np.arange(nh), indexing="xy")
            real = np.stack([grid_x, grid_y], axis=-1).reshape(nh * nw, 2)
            pad = self.max_patches - patches.shape[0]
            if pad < 0:
                raise VisionInputError(f"{patches.shape[0]} patches exceed the budget of {self.max_patches}")
            values.append(np.pad(patches, ((0, pad), (0, 0))))
            positions.append(np.pad(real, ((0, pad), (0, 0)), constant_values=-1))
            soft = patches.shape[0] // self.pool**2
        return np.stack(values).astype(np.float32), np.stack(positions).astype(np.int64), soft


class Gemma4Preprocessor(Preprocessor):
    model_types = ("gemma4", "gemma4_unified")
    encoders = (ENCODER_VISION,)
    role_specs = (
        RoleSpec.of(TokenRole.IMAGE_PAD, "<|image|>"),
        RoleSpec.of(TokenRole.VIDEO_PAD, "<|video|>"),
        RoleSpec.of(TokenRole.IMAGE_START, "<|image>"),
        RoleSpec.of(TokenRole.IMAGE_END, "<image|>"),
    )
    role_config_keys = {
        TokenRole.IMAGE_PAD: "image_token_id",
        TokenRole.VIDEO_PAD: "video_token_id",
        TokenRole.IMAGE_START: "boi_token_id",
        TokenRole.IMAGE_END: "eoi_token_id",
    }

    def setup(self) -> None:
        self.image_pixels = Gemma4Pixels(self.image_config, 280)
        self.video_pixels = Gemma4Pixels(self.video_config or self.image_config, 70)
        self.image_token = self.roles.token(TokenRole.IMAGE_PAD)
        self.video_token = self.roles.token(TokenRole.VIDEO_PAD)
        self.boi = self.roles.token(TokenRole.IMAGE_START)
        self.eoi = self.roles.token(TokenRole.IMAGE_END)
        audio = first_int(self.config.get("audio_token_id"))
        self.multimodal_ids = [self.roles.id(TokenRole.IMAGE_PAD), self.roles.id(TokenRole.VIDEO_PAD)] + ([audio] if audio is not None and audio >= 0 else [])
        pad = self.text_config.get("pad_token_id", self.config.get("pad_token_id"))
        if pad is None:
            pad = self.tokenizer.special_id("pad_token")
        self.pad_id = int(pad or 0)

    def expand(self, text: str, images: List[np.ndarray], videos: List[Video]) -> Tuple[str, Dict[str, Any]]:
        features: Dict[str, Any] = {}
        replacements: Dict[str, Any] = {}
        if images:
            values, positions, soft = [], [], []
            for image in images:
                h, w = self.image_pixels.target_size(image.shape[0], image.shape[1])
                v, p, n = self.image_pixels([image], h, w)
                values.append(v)
                positions.append(p)
                soft.append(n)
            features.update(pixel_values=np.concatenate(values), image_position_ids=np.concatenate(positions), num_soft_tokens_per_image=soft)
            replacements[self.image_token] = iterate([self.boi + self.image_token * n + self.eoi for n in soft], "image")
        if videos:
            values, positions, soft, frames = [], [], [], []
            expansions = []
            for video in videos:
                h, w = self.video_pixels.target_size(video.height, video.width)
                v, p, n = self.video_pixels(video.frames, h, w)
                values.append(v)
                positions.append(p)
                soft.append(n)
                frames.append(len(video))
                stamps = [f"{int(s // 60):02d}:{int(s % 60):02d}" for s in video.timestamps]
                expansions.append(" ".join(f"{t} {self.boi}{self.video_token * n}{self.eoi}" for t in stamps))
            # [videos, frames, max_patches, ...] like the HF video processor (one shape when the frame counts agree).
            same = len({v.shape for v in values}) == 1
            features.update(
                pixel_values_videos=np.stack(values) if same else np.concatenate(values),
                video_position_ids=np.stack(positions) if same else np.concatenate(positions),
                num_frames_per_video=frames,
                num_soft_tokens_per_video=soft,
            )
            replacements[self.video_token] = iterate(expansions, "video")
        text, counts = self.replace_unmarked(text, replacements)
        self.expect_counts(counts.get(self.image_token, 0), len(images), "image")
        self.expect_counts(counts.get(self.video_token, 0), len(videos), "video")
        return text, features

    def plan(self, ids: np.ndarray, features: Dict[str, Any]) -> PreparedPrompt:
        """One job per image and per video frame: the encoder takes a single padded item and returns its valid tokens."""
        jobs: List[VisionJob] = []
        for role, pixels, position_ids, modality in (
            (TokenRole.IMAGE_PAD, "pixel_values", "image_position_ids", "image"),
            (TokenRole.VIDEO_PAD, "pixel_values_videos", "video_position_ids", "video"),
        ):
            positions = self.positions_of(ids, role)
            if pixels not in features:
                if positions.size:
                    raise VisionInputError(f"The prompt holds {modality} placeholders but no {modality} was given")
                continue
            if modality == "image":
                counts = list(features["num_soft_tokens_per_image"])
            else:
                counts = [n for n, f in zip(features["num_soft_tokens_per_video"], features["num_frames_per_video"]) for _ in range(f)]
            values, item_positions = features[pixels], features[position_ids]
            values = values.reshape(-1, *values.shape[-2:])
            item_positions = item_positions.reshape(-1, *item_positions.shape[-2:])
            for i, targets in enumerate(split_positions(positions, counts, modality)):
                jobs.append(VisionJob({"pixel_values": values[i : i + 1], "image_position_ids": item_positions[i : i + 1]}, targets, modality))
        prepared = PreparedPrompt(ids, jobs=jobs, features=features)
        self.add_token_inputs(prepared)
        return prepared

    def add_token_inputs(self, prepared: PreparedPrompt) -> None:
        ids = prepared.input_ids
        types = np.zeros(ids.shape[0], dtype=np.int64)
        types[ids == self.roles.id(TokenRole.IMAGE_PAD)] = TOKEN_TYPE_IMAGE
        types[ids == self.roles.id(TokenRole.VIDEO_PAD)] = TOKEN_TYPE_VIDEO
        prepared.token_inputs["token_type_ids"] = types.reshape(-1, 1)
        prepared.embedding_ids = np.where(np.isin(ids, self.multimodal_ids), self.pad_id, ids)

    def from_ids(self, input_ids: Any) -> PreparedPrompt:
        prepared = super().from_ids(input_ids)
        self.add_token_inputs(prepared)
        return prepared
