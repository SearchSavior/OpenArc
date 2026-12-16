"""Media containers and the pixel operations every preprocessor shares (numpy + PIL only).

The operations reproduce the Hugging Face PIL image-processing backend bit for bit: RGB conversion composites
transparency onto white, resizing is PIL's on ``uint8`` pixels, rescaling multiplies in float64 and casts to float32,
normalization subtracts and divides in float32.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence

import numpy as np
from PIL import Image

from src.engine.openvino.vlm.errors import VisionInputError

# PIL resampling filter ids, as preprocessing configs store them.
NEAREST, LANCZOS, BILINEAR, BICUBIC, BOX, HAMMING = 0, 1, 2, 3, 4, 5


def to_rgb(image: Any) -> np.ndarray:
    """A still image as ``uint8`` [H, W, 3] RGB. Accepts PIL images and HWC / CHW / HW arrays (``uint8``, or floats
    in [0, 1] or [0, 255])."""
    if isinstance(image, Image.Image):
        if "A" in image.getbands() or image.info.get("transparency") is not None:
            rgba = image.convert("RGBA")
            background = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
            return np.array(Image.alpha_composite(background, rgba).convert("RGB"))
        return np.array(image.convert("RGB"))
    array = np.asarray(image)
    if array.ndim == 2:
        array = array[:, :, None]
    if array.ndim != 3:
        raise VisionInputError(f"An image must be 2-D or 3-D, got shape {array.shape}")
    if array.shape[-1] not in (1, 3, 4) and array.shape[0] in (1, 3, 4):
        array = np.moveaxis(array, 0, -1)
    if array.dtype != np.uint8:
        if array.size and np.allclose(array, np.round(array)) and array.min() >= 0 and array.max() <= 255:
            array = array.astype(np.uint8)
        elif array.size and array.min() >= 0 and array.max() <= 1:
            array = (array * 255).astype(np.uint8)
        else:
            raise VisionInputError("Image pixels must be uint8, or floats in [0, 1]")
    channels = array.shape[-1]
    if channels == 1:
        return np.repeat(array, 3, axis=-1)
    if channels == 4:
        return to_rgb(Image.fromarray(array, "RGBA"))
    if channels != 3:
        raise VisionInputError(f"An image must have 1, 3 or 4 channels, got {channels}")
    return np.ascontiguousarray(array)


@dataclass
class Video:
    """Decoded, already sampled frames of one video (``uint8`` [H, W, 3] each) and where they came from.

    ``frames_indices`` are the frames' indices in the source video and ``fps`` its frame rate; together they give the
    timestamps some prompts carry. Missing, they default like Hugging Face: consecutive indices and 24 fps.
    """

    frames: List[np.ndarray]
    fps: Optional[float] = None
    frames_indices: Optional[List[int]] = None
    total_num_frames: Optional[int] = None

    def __post_init__(self) -> None:
        self.frames = [to_rgb(frame) for frame in self.frames]
        if not self.frames:
            raise VisionInputError("A video must hold at least one frame")
        shapes = {frame.shape for frame in self.frames}
        if len(shapes) != 1:
            raise VisionInputError(f"All frames of a video must have the same size, got {sorted(shapes)}")
        if self.frames_indices is None:
            self.frames_indices = list(range(len(self.frames)))
        self.frames_indices = [int(i) for i in self.frames_indices]
        if len(self.frames_indices) != len(self.frames):
            raise VisionInputError(f"{len(self.frames_indices)} frame indices for {len(self.frames)} frames")
        if self.fps is not None:
            self.fps = float(self.fps)
            if not np.isfinite(self.fps) or self.fps <= 0:
                raise VisionInputError(f"Video fps must be positive, got {self.fps}")
        if self.total_num_frames is None:
            self.total_num_frames = len(self.frames)

    @classmethod
    def of(cls, video: Any, metadata: Optional[Mapping[str, Any]] = None) -> "Video":
        if isinstance(video, Video):
            return video
        metadata = dict(metadata or {})
        return cls(
            list(video),
            fps=metadata.get("fps"),
            frames_indices=metadata.get("frames_indices"),
            total_num_frames=metadata.get("total_num_frames"),
        )

    def __len__(self) -> int:
        return len(self.frames)

    @property
    def height(self) -> int:
        return int(self.frames[0].shape[0])

    @property
    def width(self) -> int:
        return int(self.frames[0].shape[1])

    @property
    def effective_fps(self) -> float:
        return 24.0 if self.fps is None else float(self.fps)

    @property
    def timestamps(self) -> List[float]:
        fps = self.effective_fps
        return [index / fps for index in self.frames_indices]

    def array(self) -> np.ndarray:
        """[T, H, W, 3] uint8."""
        return np.stack(self.frames)


# ------------------------------------------------------------------------------------------------- pixel ops
def resize(image: np.ndarray, height: int, width: int, resample: int = BICUBIC) -> np.ndarray:
    """``uint8`` [H, W, C] -> [height, width, C] with PIL."""
    if image.shape[0] == height and image.shape[1] == width:
        return image
    return np.array(Image.fromarray(image).resize((int(width), int(height)), resample=int(resample)))


def rescale_normalize(
    image: np.ndarray,
    do_rescale: bool = True,
    rescale_factor: float = 1 / 255,
    do_normalize: bool = True,
    mean: Sequence[float] = (0.5, 0.5, 0.5),
    std: Sequence[float] = (0.5, 0.5, 0.5),
) -> np.ndarray:
    """``uint8`` [H, W, C] -> float32 [C, H, W], rescaled then normalized like the HF numpy transforms."""
    chw = np.moveaxis(image, -1, 0)
    if do_rescale:
        chw = (chw.astype(np.float64) * rescale_factor).astype(np.float32)
    if do_normalize:
        if not np.issubdtype(chw.dtype, np.floating):
            chw = chw.astype(np.float32)
        m = np.asarray(mean, dtype=chw.dtype)
        s = np.asarray(std, dtype=chw.dtype)
        chw = ((chw.T - m) / s).T
    return np.ascontiguousarray(chw, dtype=np.float32)


@dataclass
class PixelConfig:
    """The resize / rescale / normalize part of a HF image or video processor config."""

    do_resize: bool = True
    resample: int = BICUBIC
    do_rescale: bool = True
    rescale_factor: float = 1 / 255
    do_normalize: bool = True
    image_mean: Sequence[float] = (0.5, 0.5, 0.5)
    image_std: Sequence[float] = (0.5, 0.5, 0.5)
    raw: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, config: Mapping[str, Any], **defaults: Any) -> "PixelConfig":
        merged = {**defaults, **{k: v for k, v in config.items() if v is not None}}
        mean = merged.get("image_mean", merged.get("norm_mean", merged.get("mean", (0.5, 0.5, 0.5))))
        std = merged.get("image_std", merged.get("norm_std", merged.get("std", (0.5, 0.5, 0.5))))
        if isinstance(mean, (int, float)):
            mean = [float(mean)] * 3
        if isinstance(std, (int, float)):
            std = [float(std)] * 3
        return cls(
            do_resize=bool(merged.get("do_resize", True)),
            resample=int(merged.get("resample", BICUBIC)),
            do_rescale=bool(merged.get("do_rescale", True)),
            rescale_factor=float(merged.get("rescale_factor", 1 / 255)),
            do_normalize=bool(merged.get("do_normalize", True)),
            image_mean=[float(v) for v in mean],
            image_std=[float(v) for v in std],
            raw=dict(merged),
        )

    def get(self, key: str, default: Any = None) -> Any:
        value = self.raw.get(key)
        return default if value is None else value

    def pixels(self, image: np.ndarray) -> np.ndarray:
        """Rescale + normalize per this config: ``uint8`` HWC -> float32 CHW."""
        return rescale_normalize(image, self.do_rescale, self.rescale_factor, self.do_normalize, self.image_mean, self.image_std)
