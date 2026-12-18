"""Deterministic test media shared by the OpenArc side and the Hugging Face reference (numpy + PIL only, so it
imports in every export venv)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
from PIL import Image

PROMPT = "Describe this."
VIDEO_FPS = 2.0


def media(image_size: Tuple[int, int] = (96, 128), frames: int = 4):
    """(image, second image, video frames): random RGB, same pixels on every call."""
    rng = np.random.default_rng(0)
    image = Image.fromarray(rng.integers(0, 255, (*image_size, 3), dtype=np.uint8))
    image2 = Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8))
    video = [Image.fromarray(rng.integers(0, 255, (64, 64, 3), dtype=np.uint8)) for _ in range(frames)]
    return image, image2, video


def request(mode: str, image_size: Tuple[int, int] = (96, 128), frames: int = 4):
    """HF-style chat content plus the images / videos / video metadata of a ``text|image|video|both`` request.
    ``order`` lists the media in prompt order (an image, a video as a list of frames, ...)."""
    image, image2, video = media(image_size, frames)
    content: List[Dict[str, Any]] = []
    images, videos, order = [], [], []
    if mode in ("image", "both"):
        content.append({"type": "image"})
        images.append(image)
        order.append(image)
    if mode in ("video", "both"):
        content.append({"type": "video"})
        videos.append(video)
        order.append(video)
    if mode == "both":
        content.append({"type": "image"})
        images.append(image2)
        order.append(image2)
    content.append({"type": "text", "text": PROMPT})
    metadata = [{"fps": VIDEO_FPS, "total_num_frames": len(video), "frames_indices": list(range(len(video)))}] if videos else None
    return [{"role": "user", "content": content}], images, videos, metadata, order
