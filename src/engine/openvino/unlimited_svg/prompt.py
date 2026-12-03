"""Unlimited-SVG's inputs from an OpenAI chat request: the image, the prompt, the token ids.

The model takes one image and the prompt it was trained on, `<image> SVG:`, with no chat template: the reference
(UnlimitedSVGForCausalLM.infer, sft_format "plain") encodes the prompt as BOS, the text before the tag, the image's
tokens, the text after it. Wrapping it in a chat template (vLLM's DeepSeek-VL2 fallback) makes the model lose the
SVG it was asked for, so the prompt here is built verbatim:

- the last user message is the request; earlier turns and system messages are not part of the prompt (the model
  answers one image at a time);
- it holds exactly one image (an `image_url` part with a base64 `data:` URL);
- its text, if it writes the `<image>` tag, is the prompt as written (the model card's client sends `<image> SVG:`);
  without the tag, the prompt is `<image>` then a space then the text, or `<image> SVG:` when there is no text.
"""

from __future__ import annotations

import base64
import binascii
import io
from collections.abc import Sequence
from typing import Any

import numpy as np
from PIL import Image, ImageOps

IMAGE_TOKEN = "<image>"
DEFAULT_PROMPT = "<image> SVG:"


def _parts(content: Any) -> list[dict[str, Any]]:
    if content is None:
        return []
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if isinstance(content, list):
        return [part for part in content if isinstance(part, dict)]
    raise ValueError(f"unsupported message content: {type(content).__name__}")


def decode_data_url(url: str) -> Image.Image:
    """A base64 `data:image/...` URL as a PIL image."""
    if not isinstance(url, str) or not url.startswith("data:image/") or "," not in url:
        raise ValueError("the image must be a base64 data URL (data:image/<type>;base64,...)")
    header, data = url.split(",", 1)
    if ";base64" not in header:
        raise ValueError("the image data URL must be base64-encoded")
    try:
        image = Image.open(io.BytesIO(base64.b64decode(data, validate=True)))
        image.load()
    except (binascii.Error, ValueError, OSError) as exc:
        raise ValueError(f"the image could not be decoded: {exc}") from exc
    return image


def request_from_messages(messages: Sequence[dict[str, Any]] | None) -> tuple[str, Image.Image]:
    """(prompt, image) of a chat request, as the module docstring describes. ValueError for a request the model
    cannot answer."""
    if not messages:
        raise ValueError("Unlimited-SVG needs a user message with one image")
    user = next((m for m in reversed(messages) if isinstance(m, dict) and m.get("role") == "user"), None)
    if user is None:
        raise ValueError("Unlimited-SVG needs a user message with one image")
    images: list[Image.Image] = []
    texts: list[str] = []
    for part in _parts(user.get("content")):
        kind = part.get("type")
        if kind == "image_url":
            image_url = part.get("image_url")
            url = image_url.get("url") if isinstance(image_url, dict) else image_url
            images.append(decode_data_url(url))
        elif kind == "text":
            texts.append(str(part.get("text") or ""))
    if len(images) != 1:
        raise ValueError(f"Unlimited-SVG takes exactly one image per request, got {len(images)}")
    text = "".join(texts)
    tags = text.count(IMAGE_TOKEN)
    if tags > 1:
        raise ValueError(f"the prompt has {tags} {IMAGE_TOKEN} tags for one image")
    if tags == 1:
        return text, images[0]
    text = text.strip()
    return (f"{IMAGE_TOKEN} {text}" if text else DEFAULT_PROMPT), images[0]


def flatten_alpha(image: Image.Image) -> Image.Image:
    """Transparent pixels composited onto white (the model card's flatten_alpha), so they do not turn black."""
    if image.mode not in ("RGBA", "LA", "PA") and "transparency" not in image.info:
        return image.convert("RGB")
    rgba = image.convert("RGBA")
    white = Image.new("RGB", rgba.size, (255, 255, 255))
    white.paste(rgba, mask=rgba.getchannel("A"))
    return white


def global_view(image: Image.Image, size: int, pad_color: Sequence[int]) -> Image.Image:
    """The model card's preparation: EXIF orientation, alpha onto white, the long edge scaled to `size` (bicubic)
    and centred on a `pad_color` square, no tiling."""
    image = flatten_alpha(ImageOps.exif_transpose(image))
    return ImageOps.pad(image, (size, size), method=Image.Resampling.BICUBIC, color=tuple(pad_color))


def pixel_values(image: Image.Image, size: int, pad_color: Sequence[int], mean: Sequence[float],
                 std: Sequence[float]) -> np.ndarray:
    """[1, 3, size, size] float32, normalized as the reference's BasicImageTransform."""
    view = np.asarray(global_view(image, size, pad_color), dtype=np.float32) / 255.0
    view = (view - np.asarray(mean, np.float32)) / np.asarray(std, np.float32)
    return np.ascontiguousarray(view.transpose(2, 0, 1)[None])


def prompt_ids(encode, prompt: str, image_token_id: int, image_tokens: int, bos_token_id: int) -> tuple[list[int], int]:
    """The reference's ids: BOS, the text before the tag, `image_tokens` image ids, the text after; each text
    encoded alone without special tokens (`encode(text) -> ids`). Returns (ids, index of the first image id)."""
    before, after = prompt.split(IMAGE_TOKEN, 1)
    head = [bos_token_id] + list(encode(before))
    return head + [image_token_id] * image_tokens + list(encode(after)), len(head)
