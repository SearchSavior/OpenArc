"""d1 media: pictures, videos and audio clips decoded and prepared as the checkpoint's processors prepare them.

Each item becomes its prompt markup (placeholder tokens the model fills with the item's features) and the input of
its encoder graph. Pictures and video frames are patched in raster order, the vision graph's layout; clips become
log-mel features. The settings are the checkpoint's own (`processor_config.json`, `config.json`).
"""

from __future__ import annotations

import base64
import binascii
import io
import json
import math
import shutil
import subprocess
import tempfile
from dataclasses import dataclass
from fractions import Fraction
from functools import cached_property
from pathlib import Path

import numpy as np
from PIL import Image

KINDS = ("image", "video", "audio")


class MediaError(ValueError):
    """A media item that cannot be read: a bad request, not a model failure."""


@dataclass(frozen=True)
class MediaItem:
    """One decoded item: its kind, its markup in the prompt and its encoder's input."""

    kind: str
    markup: str
    inputs: np.ndarray  # pictures: [N, H, W, P] raster patches; clips: [1, mels, frames]


@dataclass(frozen=True)
class MediaSettings:
    """The checkpoint's media processing."""

    patch: int = 16
    merge: int = 2
    temporal: int = 2
    max_pixels: int = 1024 * 1024  # every picture is first bounded at this many pixels (`d1_vision_max_pixels`)
    image_min_pixels: int = 65536
    image_max_pixels: int = 16777216
    video_min_pixels: int = 4096
    video_max_pixels: int = 25165824
    video_fps: float = 2.0
    video_min_frames: int = 4
    video_max_frames: int = 768
    mean: float = 0.5
    std: float = 0.5
    audio: dict | None = None  # the feature extractor's settings; None for a checkpoint without audio
    tokens: dict | None = None  # placeholder and marker token strings

    @classmethod
    def from_dir(cls, path: str | Path) -> "MediaSettings":
        path = Path(path)
        config = json.loads((path / "config.json").read_text())
        processor = json.loads((path / "processor_config.json").read_text())
        image, video = processor["image_processor"], processor["video_processor"]
        if video.get("cap_pixels_per_frame"):
            raise ValueError("a per-frame video pixel cap is not supported")
        if set(image["image_mean"]) != {image["image_mean"][0]} or set(image["image_std"]) != {image["image_std"][0]}:
            raise ValueError("per-channel image normalization is not supported")
        return cls(
            patch=image["patch_size"], merge=image["merge_size"], temporal=image["temporal_patch_size"],
            max_pixels=config.get("d1_vision_max_pixels") or 1024 * 1024,
            image_min_pixels=image["size"]["shortest_edge"], image_max_pixels=image["size"]["longest_edge"],
            video_min_pixels=video["size"]["shortest_edge"], video_max_pixels=video["size"]["longest_edge"],
            video_fps=video.get("fps", 2.0), video_min_frames=video.get("min_frames", 4),
            video_max_frames=video.get("max_frames", 768), mean=image["image_mean"][0], std=image["image_std"][0],
            audio=processor.get("feature_extractor"),
            tokens={"image": processor.get("image_token", "<|image|>"), "video": processor.get("video_token", "<|video|>"),
                    "audio": processor.get("audio_token", "<|audio|>"),
                    "start": processor.get("vision_start_token", "<|vision_start|>"),
                    "end": processor.get("vision_end_token", "<|vision_end|>")},
        )

    def wrap(self, inner: str) -> str:
        return f"{self.tokens['start']}{inner}{self.tokens['end']}"


# --------------------------------------------------------------------------- #
# decoding
# --------------------------------------------------------------------------- #


def decode(item) -> tuple[str, bytes]:
    """A data URL or `{content_type, base64}` object as its content type and bytes."""
    if isinstance(item, str):
        head, _, data = item.partition(",")
        content_type = head.removeprefix("data:").removesuffix(";base64")
    else:
        content_type, data = item.content_type, item.base64
    try:
        return content_type.strip().lower(), base64.b64decode(data, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise MediaError(f"invalid Base64 in a {content_type or 'media'} item") from exc


def kind_of(content_type: str) -> str:
    kind = content_type.split("/")[0]
    if kind not in KINDS:
        raise MediaError(f"unsupported media type {content_type!r}: pictures, video or audio")
    return kind


def open_image(data: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except Exception as exc:
        raise MediaError(f"cannot read the picture: {exc}") from exc
    return image.convert("RGB")


def read_audio(data: bytes) -> tuple[np.ndarray, int]:
    """A clip (WAV, FLAC, OGG, MP3) as a mono float32 waveform and its rate."""
    import soundfile

    try:
        wave, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    except Exception as exc:
        raise MediaError(f"cannot read the audio clip: {exc}") from exc
    if wave.size == 0:
        raise MediaError("the audio clip is empty")
    return wave.mean(axis=1).astype(np.float32), rate


def read_video(data: bytes, max_bytes: int = 2 << 30) -> tuple[list[Image.Image], float]:
    """A video file's frames and frame rate, decoded with ffmpeg."""
    if shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None:
        raise MediaError("video files need ffmpeg and ffprobe on the server; send the frames with their fps instead")
    with tempfile.NamedTemporaryFile(suffix=".video") as f:
        f.write(data)
        f.flush()
        probe = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                "stream=width,height,avg_frame_rate", "-of", "json", f.name],
                               capture_output=True, text=True)
        streams = json.loads(probe.stdout or "{}").get("streams") or []
        if probe.returncode or not streams:
            raise MediaError("cannot read the video: no video stream")
        width, height = streams[0]["width"], streams[0]["height"]
        rate = streams[0].get("avg_frame_rate") or "0/1"
        fps = float(Fraction(rate)) if not rate.endswith("/0") else 0.0
        if fps <= 0:
            raise MediaError("cannot read the video's frame rate")
        raw = subprocess.run(["ffmpeg", "-v", "error", "-i", f.name, "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1"],
                             capture_output=True)
    if raw.returncode:
        raise MediaError(f"cannot decode the video: {raw.stderr.decode(errors='replace').strip()[:200]}")
    if len(raw.stdout) > max_bytes:
        raise MediaError("the video is too long to decode")
    frames = np.frombuffer(raw.stdout, np.uint8).reshape(-1, height, width, 3)
    return [Image.fromarray(frame) for frame in frames], fps


# --------------------------------------------------------------------------- #
# pictures and video
# --------------------------------------------------------------------------- #


def smart_resize(height: int, width: int, factor: int, min_pixels: int, max_pixels: int,
                 frames: int | None = None, temporal: int = 2) -> tuple[int, int]:
    """Height and width, multiples of `factor`, near the original aspect, the pixels (over the frame groups, for a
    video) within [min_pixels, max_pixels]."""
    count = 1
    if frames is not None:
        if frames < temporal:
            raise MediaError(f"a video needs at least {temporal} frames")
        if height < factor or width < factor:
            scale = max(factor / height, factor / width)
            height, width = int(height * scale), int(width * scale)
        count = round(frames / temporal) * temporal
    if max(height, width) / min(height, width) > 200:
        raise MediaError("a picture's longer side can be at most 200 times its shorter side")
    h, w = round(height / factor) * factor, round(width / factor) * factor
    total = frames if frames is not None else 1
    if count * h * w > max_pixels:
        beta = math.sqrt(total * height * width / max_pixels)
        h, w = max(factor, math.floor(height / beta / factor) * factor), max(factor, math.floor(width / beta / factor) * factor)
    elif count * h * w < min_pixels:
        beta = math.sqrt(min_pixels / (total * height * width))
        h, w = math.ceil(height * beta / factor) * factor, math.ceil(width * beta / factor) * factor
    return h, w


def cap_pixels(image: Image.Image, max_pixels: int) -> Image.Image:
    """A picture downscaled to at most `max_pixels`, bicubic."""
    w, h = image.size
    if w * h <= max_pixels:
        return image
    scale = math.sqrt(max_pixels / (w * h))
    return image.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.BICUBIC)


def normalized(frames: list[Image.Image], size: tuple[int, int], s: MediaSettings) -> np.ndarray:
    """Frames resized (bicubic) to (height, width), as [T, 3, H, W] float32 in [-1, 1] for mean and std 0.5."""
    h, w = size
    out = np.stack([np.asarray(f.resize((w, h), Image.Resampling.BICUBIC) if f.size != (w, h) else f, np.float32)
                    for f in frames])
    return ((out / 255.0 - s.mean) / s.std).transpose(0, 3, 1, 2).astype(np.float32)


def patches(frames: np.ndarray, s: MediaSettings) -> np.ndarray:
    """[T, 3, H, W] frames (T a multiple of the temporal patch) as raster patches [T / temporal, H/p, W/p, P],
    each patch (channel, time, row, column) flattened."""
    t, c, h, w = frames.shape
    p, tp = s.patch, s.temporal
    x = frames.reshape(t // tp, tp, c, h // p, p, w // p, p)
    return x.transpose(0, 3, 5, 2, 1, 4, 6).reshape(t // tp, h // p, w // p, c * tp * p * p)


def image_item(image: Image.Image, s: MediaSettings) -> MediaItem:
    image = cap_pixels(image, s.max_pixels)
    factor = s.patch * s.merge
    h, w = smart_resize(image.height, image.width, factor, s.image_min_pixels, s.image_max_pixels)
    frames = np.repeat(normalized([image], (h, w), s), s.temporal, axis=0)  # a picture is its frame, repeated in time
    tokens = (h // s.patch) * (w // s.patch) // s.merge**2
    return MediaItem("image", s.wrap(s.tokens["image"] * tokens), patches(frames, s))


def sample_frames(total: int, fps: float, s: MediaSettings) -> list[int]:
    """The frames read: `s.video_fps` a second, at least `video_min_frames`, at most `video_max_frames`."""
    count = min(max(int(total / fps * s.video_fps), s.video_min_frames), s.video_max_frames, total)
    return np.linspace(0, total - 1, count).round().astype(int).tolist()


def video_item(frames: list[Image.Image], fps: float, s: MediaSettings) -> MediaItem:
    """A video's sampled frames in groups of `temporal`, each group's markup led by its time in seconds."""
    if not frames:
        raise MediaError("a video needs frames")
    indices = sample_frames(len(frames), fps, s)
    picked = [frames[i].convert("RGB") for i in indices]
    factor = s.patch * s.merge
    h, w = smart_resize(picked[0].height, picked[0].width, factor, s.video_min_pixels, s.video_max_pixels,
                        frames=len(picked), temporal=s.temporal)
    if pad := -len(picked) % s.temporal:  # the last group repeats its last frame
        picked += picked[-1:] * pad
        indices += indices[-1:] * pad
    times = [(indices[i] + indices[i + s.temporal - 1]) / 2 / fps for i in range(0, len(indices), s.temporal)]
    tokens = (h // s.patch) * (w // s.patch) // s.merge**2
    group = s.wrap(s.tokens["video"] * tokens)
    markup = s.wrap("".join(f"<{t:.1f} seconds>{group}" for t in times))
    return MediaItem("video", markup, patches(normalized(picked, (h, w), s), s))


# --------------------------------------------------------------------------- #
# audio
# --------------------------------------------------------------------------- #


def resample(wave: np.ndarray, rate: int, target: int, zeros: int = 6, rolloff: float = 0.99) -> np.ndarray:
    """A waveform at `target` Hz: a Hann-windowed sinc over `zeros` zero crossings, cut at `rolloff` of the lower
    Nyquist, one filter per output phase (torchaudio's default resampling, as the checkpoints were trained on)."""
    if rate == target:
        return wave
    gcd = math.gcd(int(rate), int(target))
    old, new = int(rate) // gcd, int(target) // gcd
    cut = min(old, new) * rolloff
    width = math.ceil(zeros * old / cut)
    t = (np.arange(0, -new, -1, dtype=np.float64)[:, None] / new
         + np.arange(-width, width + old, dtype=np.float64)[None] / old) * cut
    t = np.clip(t, -zeros, zeros)
    window = np.cos(t * math.pi / zeros / 2) ** 2
    t = t * math.pi
    with np.errstate(invalid="ignore", divide="ignore"):
        kernel = np.where(t == 0, 1.0, np.sin(t) / t) * window * (cut / old)
    x = np.pad(wave.astype(np.float64), (width, width + old))
    count = (len(x) - kernel.shape[1]) // old + 1
    frames = np.lib.stride_tricks.as_strided(x, (count, kernel.shape[1]), (x.strides[0] * old, x.strides[0]))
    out = (frames @ kernel.T).reshape(-1)
    return out[:math.ceil(new * len(wave) / old)].astype(np.float32)


def _mel_hz(mel: np.ndarray) -> np.ndarray:
    """Slaney mel to hertz: linear below 1 kHz, logarithmic above."""
    step = math.log(6.4) / 27.0
    return np.where(mel >= 15.0, 1000.0 * np.exp(step * (mel - 15.0)), 200.0 * mel / 3.0)


def _hz_mel(hz: float) -> float:
    return 15.0 + math.log(hz / 1000.0) * 27.0 / math.log(6.4) if hz >= 1000 else 3.0 * hz / 200.0


class LogMel:
    """The clip front end: whole frames (right-padded), a Hann-windowed STFT without centering, Slaney mel power,
    log10 floored, offset and scaled."""

    def __init__(self, settings: dict):
        self.rate = settings["sampling_rate"]
        self.n_fft, self.hop, self.win = settings["n_fft"], settings["hop_length"], settings["win_length"]
        self.mels, self.floor = settings["feature_size"], settings["log_floor"]
        self.offset, self.divisor = settings["normalization_offset"], settings["normalization_divisor"]
        self.stride = settings["encoder_stride"]
        if self.win != self.n_fft:
            raise ValueError("a window shorter than the FFT is not supported")

    @cached_property
    def filters(self) -> np.ndarray:
        """[mels, n_fft/2 + 1] triangular Slaney-normalized filters from 0 Hz to Nyquist."""
        edges = _mel_hz(np.linspace(_hz_mel(0.0), _hz_mel(self.rate / 2), self.mels + 2))
        bins = np.linspace(0, self.rate // 2, self.n_fft // 2 + 1)
        slopes = edges[None, :] - bins[:, None]
        widths = np.diff(edges)
        down, up = -slopes[:, :-2] / widths[:-1], slopes[:, 2:] / widths[1:]
        filters = np.maximum(0.0, np.minimum(down, up)) * (2.0 / (edges[2:] - edges[:-2]))[None]
        return filters.T.astype(np.float32)

    @cached_property
    def window(self) -> np.ndarray:
        n = np.arange(self.win)
        return (0.5 - 0.5 * np.cos(2 * np.pi * n / self.win)).astype(np.float32)  # periodic Hann

    def frames(self, samples: int) -> int:
        padded = self.n_fft if samples < self.n_fft else samples + (-(samples - self.n_fft) % self.hop)
        return 1 + (padded - self.n_fft) // self.hop

    def __call__(self, wave: np.ndarray) -> np.ndarray:
        """[mels, frames] features of a mono clip at `rate`."""
        count = self.frames(len(wave))
        x = np.pad(wave.astype(np.float32), (0, (count - 1) * self.hop + self.n_fft - len(wave)))
        windows = np.lib.stride_tricks.as_strided(x, (count, self.n_fft), (x.strides[0] * self.hop, x.strides[0]))
        power = np.abs(np.fft.rfft(windows * self.window, n=self.n_fft)).astype(np.float32) ** 2
        mel = self.filters @ power.T
        log_mel = np.maximum(np.log10(np.maximum(mel, np.finfo(np.float32).tiny)), self.floor)  # floored after the log
        return ((log_mel + self.offset) / self.divisor).astype(np.float32)


def audio_item(wave: np.ndarray, rate: int, s: MediaSettings, front: LogMel) -> MediaItem:
    wave = resample(wave, rate, front.rate)
    features = front(wave)
    tokens = -(features.shape[1] // -front.stride)
    return MediaItem("audio", s.wrap(s.tokens["audio"] * tokens), features[None])
