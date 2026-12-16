"""LFM3-VL and LFM3-Omni preprocessing (the checkpoints' remote ``Lfm3VlProcessor`` / ``Lfm3OmniProcessor``, whose image
and video processors are ``Qwen2VLImageProcessor`` / ``Qwen3VLVideoProcessor``).

LFM3-VL keeps the template's ``<|vision_start|><|image|><|vision_end|>`` and repeats ``<|image|>`` once per merged
token; a video's ``<|video|>`` becomes one ``<t seconds><|vision_start|><|video|>...<|vision_end|>`` per frame group.
LFM3-Omni first unwraps the template's markers, then wraps each image, each frame group and each whole video in its
own markers (``vision_markers``).

The encoder takes one image or video per call with its patches in raster order, [groups, grid_h, grid_w, patch_dim];
the Qwen processors emit merge-block order, which the plan undoes.
"""

from __future__ import annotations

import math
import re
from typing import Any, Dict, List, Tuple

import numpy as np

from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.preprocess.base import Preprocessor, first_int, iterate, split_positions
from src.engine.openvino.vlm.preprocess.media import Video
from src.engine.openvino.vlm.preprocess.prepared import ENCODER_VISION, PreparedPrompt, VisionJob
from src.engine.openvino.vlm.preprocess.qwen import QwenVisionProcessor, grids_of, merge_order
from src.engine.openvino.vlm.text.chat_template import MARK_START
from src.engine.openvino.vlm.text.roles import RoleSpec, TokenRole

OMNI_SUPPRESSED_TOKENS = (
    "audio_token_id",
    "audio_out_token_id",
    "image_token_id",
    "video_token_id",
    "audio_start_token_id",
    "mixed_start_token_id",
)


def group_timestamps(indices: List[int], fps: float, temporal: int) -> List[float]:
    indices = list(indices)
    if len(indices) % temporal:
        indices.extend(indices[-1] for _ in range(temporal - len(indices) % temporal))
    return [(indices[i] + indices[i + temporal - 1]) / (2 * fps) for i in range(0, len(indices), temporal)]


class LFM3VLPreprocessor(Preprocessor):
    model_types = ("lfm3_vl",)
    encoders = (ENCODER_VISION,)
    role_specs = (
        RoleSpec.of(TokenRole.IMAGE_PAD, "<|image|>"),
        RoleSpec.of(TokenRole.VIDEO_PAD, "<|video|>"),
        RoleSpec.of(TokenRole.VISION_START, "<|vision_start|>"),
        RoleSpec.of(TokenRole.VISION_END, "<|vision_end|>"),
    )
    role_config_keys = {
        TokenRole.IMAGE_PAD: "image_token_id",
        TokenRole.VIDEO_PAD: "video_token_id",
        TokenRole.VISION_START: "vision_start_token_id",
        TokenRole.VISION_END: "vision_end_token_id",
    }

    def setup(self) -> None:
        self.vision = QwenVisionProcessor(self.image_config, self.video_config)
        self.encoder_merge = int(self.config.get("downsample_factor", self.vision.merge))
        self.image_token = self.roles.token(TokenRole.IMAGE_PAD)
        self.video_token = self.roles.token(TokenRole.VIDEO_PAD)
        self.start = self.roles.token(TokenRole.VISION_START)
        self.end = self.roles.token(TokenRole.VISION_END)

    def image_tokens(self, grid) -> int:
        return int(np.prod(grid)) // self.vision.merge**2

    def frame_tokens(self, grid) -> int:
        return int(grid[1] * grid[2]) // self.vision.video_merge**2

    def image_expansion(self, grid) -> str:
        return self.image_token * self.image_tokens(grid)

    def video_expansion(self, grid, video: Video) -> str:
        stamps = group_timestamps(video.frames_indices, video.effective_fps, self.vision.video_temporal)
        return "".join(f"<{s:.1f} seconds>" + self.start + self.video_token * self.frame_tokens(grid) + self.end for s in stamps)

    def unwrap(self, text: str) -> str:
        return text

    def expand(self, text: str, images: List[np.ndarray], videos: List[Video]) -> Tuple[str, Dict[str, Any]]:
        features: Dict[str, Any] = {}
        replacements: Dict[str, Any] = {}
        text = self.unwrap(text)
        if images:
            features.update(self.vision.process_images(images))
            replacements[self.image_token] = iterate([self.image_expansion(g) for g in grids_of(features["image_grid_thw"])], "image")
        if videos:
            features.update(self.vision.process_videos(videos))
            grids = grids_of(features["video_grid_thw"])
            replacements[self.video_token] = iterate([self.video_expansion(g, v) for g, v in zip(grids, videos)], "video")
        text, counts = self.replace_unmarked(text, replacements)
        self.expect_counts(counts.get(self.image_token, 0), len(images), "image")
        self.expect_counts(counts.get(self.video_token, 0), len(videos), "video")
        return text, features

    def plan(self, ids: np.ndarray, features: Dict[str, Any]) -> PreparedPrompt:
        jobs: List[VisionJob] = []
        for role, pixels, grids_key, modality in (
            (TokenRole.IMAGE_PAD, "pixel_values", "image_grid_thw", "image"),
            (TokenRole.VIDEO_PAD, "pixel_values_videos", "video_grid_thw", "video"),
        ):
            positions = self.positions_of(ids, role)
            if pixels not in features:
                if positions.size:
                    raise VisionInputError(f"The prompt holds {modality} placeholders but no {modality} was given")
                continue
            grids = grids_of(features[grids_key])
            merge = self.vision.merge if modality == "image" else self.vision.video_merge
            targets = split_positions(positions, [int(np.prod(g)) // merge**2 for g in grids], modality)
            values = np.asarray(features[pixels], dtype=np.float32)
            offset = 0
            for grid, target in zip(grids, targets):
                count = int(np.prod(grid))
                patches = values[offset : offset + count]
                raster = np.empty_like(patches)
                raster[merge_order([grid], self.encoder_merge)] = patches
                jobs.append(VisionJob({"pixel_values": raster.reshape(grid[0], grid[1], grid[2], -1)}, target, modality))
                offset += count
        return PreparedPrompt(ids, jobs=jobs, features=features)


class LFM3OmniPreprocessor(LFM3VLPreprocessor):
    """Text, image and video half of LFM3-Omni (no audio). Text decoding masks the speech-mode and media tokens, as
    ``generate(generation_mode="text")`` does upstream."""

    model_types = ("lfm3_omni",)
    role_specs = (
        RoleSpec.of(TokenRole.IMAGE_PAD, "<|image|>"),
        RoleSpec.of(TokenRole.VIDEO_PAD, "<|video|>"),
        RoleSpec.of(TokenRole.VISION_START, ("<|media_start|>", "<|vision_start|>")),
        RoleSpec.of(TokenRole.VISION_END, ("<|media_end|>", "<|vision_end|>")),
    )
    role_config_keys = {TokenRole.IMAGE_PAD: "image_token_id", TokenRole.VIDEO_PAD: "video_token_id"}

    def setup(self) -> None:
        super().setup()
        config = self.processor_config
        for key, role in (("vision_start_token", TokenRole.VISION_START), ("vision_end_token", TokenRole.VISION_END)):
            token = config.get(key)
            if token and self.tokenizer.token_to_id(token) is not None:
                setattr(self, "start" if role is TokenRole.VISION_START else "end", token)
        self.vision_markers = bool(config.get("vision_markers", True))
        self.audio_token = config.get("audio_token", "<|audio|>")

    def wrap(self, text: str) -> str:
        return self.start + text + self.end if self.vision_markers else text

    def unwrap(self, text: str) -> str:
        wrapped = {self.start + t + self.end: t for t in (self.image_token, self.video_token, self.audio_token)}
        pattern = re.compile(f"(?<!{MARK_START})(" + "|".join(map(re.escape, wrapped)) + ")")
        return pattern.sub(lambda m: wrapped[m.group(1)], text)

    def image_expansion(self, grid) -> str:
        return self.wrap(super().image_expansion(grid))

    def video_expansion(self, grid, video: Video) -> str:
        if video.fps is None:
            raise VisionInputError("LFM3-Omni prompts carry frame timestamps: pass the video's fps and frame indices")
        stamps = group_timestamps(video.frames_indices, round(float(video.fps), 6), self.vision.video_temporal)[: int(grid[0])]
        tokens = self.frame_tokens(grid)
        return self.wrap("".join(f"<{s:.1f} seconds>" + self.wrap(self.video_token * tokens) for s in stamps))

    @property
    def suppressed_token_ids(self) -> frozenset:
        ids = set()
        for key in OMNI_SUPPRESSED_TOKENS:
            value = self.config.get(key)
            for v in value if isinstance(value, (list, tuple)) else [value]:
                if v is not None and int(v) >= 0:
                    ids.add(int(v))
        return frozenset(ids)
