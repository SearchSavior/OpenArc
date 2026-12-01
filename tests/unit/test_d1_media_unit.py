"""d1 media decoding and preparation (src/engine/openvino/d1/media.py), without a checkpoint."""

import base64
import io
import math
import shutil
import subprocess

import numpy as np
import pytest
import soundfile as sf
from PIL import Image

from d1_support import DATA, data_url
from src.engine.openvino.d1 import media as M
from src.server.schemas.modeling.contract_d1 import EncodedMedia

SETTINGS = M.MediaSettings(max_pixels=1638400, image_max_pixels=2097152, video_max_frames=384,
                           audio={"sampling_rate": 16000, "n_fft": 400, "hop_length": 160, "win_length": 400,
                                  "feature_size": 128, "log_floor": -12.0, "normalization_offset": 4.0,
                                  "normalization_divisor": 4.0, "encoder_stride": 8},
                           tokens={"image": "<|image|>", "video": "<|video|>", "audio": "<|audio|>",
                                   "start": "<|vision_start|>", "end": "<|vision_end|>"})


def wav_bytes(wave: np.ndarray, rate: int, fmt: str = "WAV") -> bytes:
    buf = io.BytesIO()
    sf.write(buf, wave, rate, format=fmt)
    return buf.getvalue()


def test_decode_takes_data_urls_and_content_type_objects():
    assert M.decode("data:image/PNG;base64,AAEC") == ("image/png", b"\x00\x01\x02")
    assert M.decode(EncodedMedia(content_type="audio/wav", base64="AAEC")) == ("audio/wav", b"\x00\x01\x02")
    with pytest.raises(M.MediaError, match="invalid Base64"):
        M.decode("data:image/png;base64,not base64!")


def test_kind_of_routes_files_by_content_type():
    assert [M.kind_of(t) for t in ("image/webp", "video/mp4", "audio/mpeg")] == ["image", "video", "audio"]
    with pytest.raises(M.MediaError, match="unsupported"):
        M.kind_of("application/pdf")


def test_unreadable_pictures_and_clips_are_media_errors():
    with pytest.raises(M.MediaError):
        M.open_image(b"not a picture")
    with pytest.raises(M.MediaError):
        M.read_audio(b"not audio")
    assert issubclass(M.MediaError, ValueError)  # a bad request, never a model failure


def test_read_audio_averages_channels_and_reads_flac():
    left, right = np.full(1600, 0.5, np.float32), np.full(1600, -0.25, np.float32)
    wave, rate = M.read_audio(wav_bytes(np.stack([left, right], 1), 16000))
    assert rate == 16000 and wave.shape == (1600,) and np.allclose(wave, 0.125, atol=1e-4)
    wave, rate = M.read_audio(wav_bytes(left, 22050, "FLAC"))
    assert rate == 22050 and np.allclose(wave, 0.5, atol=1e-4)


def test_resample_keeps_length_and_pitch():
    rate = 44100
    tone = np.sin(2 * np.pi * 440 * np.arange(rate) / rate).astype(np.float32)
    out = M.resample(tone, rate, 16000)
    assert len(out) == math.ceil(len(tone) * 16000 / rate)
    peak = np.argmax(np.abs(np.fft.rfft(out))) * 16000 / len(out)
    assert abs(peak - 440) < 2
    assert M.resample(tone, 16000, 16000) is tone


def test_log_mel_frames_and_audio_tokens():
    front = M.LogMel(SETTINGS.audio)
    assert front.filters.shape == (128, 201) and np.all(front.filters >= 0)
    for samples, frames in ((100, 1), (400, 1), (16000, 99), (52800, 329)):
        assert front.frames(samples) == frames
    item = M.audio_item(np.zeros(16000, np.float32), 16000, SETTINGS, front)
    assert item.inputs.shape == (1, 128, 99)
    assert item.markup == "<|vision_start|>" + "<|audio|>" * 13 + "<|vision_end|>"  # ceil(99 / 8)
    assert np.all(item.inputs == (-12 + 4) / 4)  # silence: the log floor


@pytest.mark.parametrize("h, w", [(480, 640), (30, 100), (1500, 2000), (777, 333), (32, 32)])
def test_pictures_resize_to_whole_patches_within_the_pixel_budget(h, w):
    rh, rw = M.smart_resize(h, w, 32, SETTINGS.image_min_pixels, SETTINGS.image_max_pixels)
    assert rh % 32 == 0 and rw % 32 == 0
    assert SETTINGS.image_min_pixels <= rh * rw <= SETTINGS.image_max_pixels
    assert abs(rh / rw - h / w) / (h / w) < 0.35


def test_extreme_aspect_ratios_are_refused():
    with pytest.raises(M.MediaError, match="200 times"):
        M.smart_resize(10, 3000, 32, 65536, 2097152)


def test_picture_patches_and_markup():
    image = Image.open(DATA / "shapes.png").convert("RGB")
    item = M.image_item(image, SETTINGS)
    assert item.inputs.shape == (1, 30, 40, 1536)  # 480 x 640 in 16 px patches, time-doubled patch
    assert item.markup == "<|vision_start|>" + "<|image|>" * (30 * 40 // 4) + "<|vision_end|>"
    assert item.inputs.min() >= -1 and item.inputs.max() <= 1
    # the white corner patch is all ones, its two time copies equal
    corner = item.inputs[0, 0, 0].reshape(3, 2, 16, 16)
    assert np.allclose(corner, 1) and np.array_equal(corner[:, 0], corner[:, 1])


def test_large_pictures_are_capped_first():
    big = Image.new("RGB", (4000, 3000), "white")
    assert M.cap_pixels(big, 1638400).size[0] * M.cap_pixels(big, 1638400).size[1] <= 1638400
    assert M.cap_pixels(Image.new("RGB", (10, 10)), 1638400).size == (10, 10)


def test_video_frame_sampling():
    assert M.sample_frames(8, 4, SETTINGS) == [0, 2, 5, 7]  # 2 s at 2 fps, but at least 4 frames
    assert len(M.sample_frames(24 * 60, 24, SETTINGS)) == 120  # a minute at 2 fps
    assert len(M.sample_frames(24 * 3600, 24, SETTINGS)) == 384  # capped
    assert M.sample_frames(3, 30, SETTINGS) == [0, 1, 2]  # never more than the frames


def test_video_groups_carry_their_timestamps():
    frames = [Image.open(DATA / f"moving_square_{i}.png").convert("RGB") for i in range(8)]
    item = M.video_item(frames, 4, SETTINGS)
    assert item.inputs.shape[0] == 2  # 4 frames in groups of 2
    assert item.markup.startswith("<|vision_start|><0.2 seconds><|vision_start|><|video|>")
    assert "<1.5 seconds>" in item.markup and item.markup.endswith("<|vision_end|><|vision_end|>")
    with pytest.raises(M.MediaError, match="at least 2 frames"):
        M.video_item(frames[:1], 4, SETTINGS)


@pytest.mark.skipif(shutil.which("ffmpeg") is None or shutil.which("ffprobe") is None, reason="needs ffmpeg")
def test_video_files_decode_with_ffmpeg(tmp_path):
    for i in range(8):
        Image.open(DATA / f"moving_square_{i}.png").save(tmp_path / f"f{i}.png")
    out = tmp_path / "clip.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-framerate", "4", "-i", str(tmp_path / "f%d.png"), "-pix_fmt", "yuv420p",
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", str(out)], check=True)
    frames, fps = M.read_video(out.read_bytes())
    assert len(frames) == 8 and fps == pytest.approx(4) and frames[0].size == (160, 120)
    with pytest.raises(M.MediaError):
        M.read_video(b"not a video")


def test_data_urls_of_test_files_round_trip():
    content_type, data = M.decode(data_url("@three_beeps.wav"))
    assert content_type == "audio/x-wav" or content_type == "audio/wav"
    wave, rate = M.read_audio(data)
    assert rate == 16000 and len(wave) == 4 * 16000
    assert base64.b64decode(data_url("@shapes.png").split(",")[1]) == (DATA / "shapes.png").read_bytes()
