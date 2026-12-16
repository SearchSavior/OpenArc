"""MiniCPM preprocessing math (positions, windows, sin-cos, 4.7 canvas M-RoPE), checked against Hugging Face transformers' own code."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
vision_utils = pytest.importorskip("transformers.vision_utils")
mcpm47 = pytest.importorskip("transformers.models.minicpmv4_7.modeling_minicpmv4_7")

from src.engine.openvino.vlm.errors import VisionInputError  # noqa: E402
from src.engine.openvino.vlm.preprocess.minicpm import (  # noqa: E402
    canvas_positions,
    grouping_index,
    nearest_position_ids,
    sincos_1d,
    sincos_2d,
    window_index,
)

SIZES = [(1, 1), (3, 5), (8, 8), (13, 7), (26, 40), (28, 40), (70, 32), (100, 3)]


@pytest.mark.parametrize("side", [14, 32, 70])
@pytest.mark.parametrize("size", SIZES)
def test_nearest_position_ids_match_hf(size, side):
    ref = vision_utils.get_vision_nearest_position_ids(torch.tensor([size]), side).numpy()
    np.testing.assert_array_equal(nearest_position_ids(*size, side), ref)


@pytest.mark.parametrize("kernel", [2, 4])
@pytest.mark.parametrize("size", SIZES)
def test_window_index_matches_hf(size, kernel):
    """MiniCPM-V 4.6 window attention: HF calls get_vision_window_index with merge 1 / patch 1 per crop."""
    ref, _ = vision_utils.get_vision_window_index(torch.tensor([[1, *size]]), spatial_merge_size=1, window_size=kernel, patch_size=1)
    np.testing.assert_array_equal(window_index(*size, kernel), ref.numpy())


def test_grouping_index_blocks():
    idx = grouping_index(4, 6, 2)
    assert sorted(idx.tolist()) == list(range(24))
    assert idx[:4].tolist() == [0, 1, 6, 7]
    assert idx[4:8].tolist() == [2, 3, 8, 9]
    with pytest.raises(VisionInputError):
        grouping_index(5, 6, 2)


def _ref_sincos_1d(embed_dim, pos):
    """The MiniCPM resampler's get_1d_sincos_pos_embed_from_grid (remote code), verbatim in numpy."""
    omega = np.arange(embed_dim // 2, dtype=np.float32)
    omega /= embed_dim / 2.0
    omega = 1.0 / 10000**omega
    out = np.einsum("hw,d->hwd", pos, omega)
    return np.concatenate([np.sin(out), np.cos(out)], axis=-1)


def test_sincos_matches_resampler_reference():
    h, w, dim = 5, 7, 32
    grid_w, grid_h = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    ref = np.concatenate([_ref_sincos_1d(dim // 2, grid_w), _ref_sincos_1d(dim // 2, grid_h)], axis=-1)
    np.testing.assert_allclose(sincos_2d(dim, h, w), ref, rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(sincos_1d(dim, np.arange(4.0)), _ref_sincos_1d(dim, np.arange(4.0)[None])[0], rtol=1e-6)


# --------------------------------------------------------------------------------------- 4.7 canvas M-RoPE
TEXT, IMAGE, VIDEO = 5, 900, 901
IM_START, IM_END, SL_START, SL_END, NEWLINE = 910, 911, 912, 913, 914
MARKERS = dict(slice_start_id=SL_START, slice_end_id=SL_END, image_start_id=IM_START, image_end_id=IM_END, newline_id=NEWLINE)


def _crop(ids, types, sizes, size, merge, token, start, end):
    count = (size[0] // merge) * (size[1] // merge)
    ids += [start] + [token] * count + [end]
    types += [0] + [1 if token == IMAGE else 2] * count + [0]
    sizes.append(size)


def _image(ids, types, sizes, thumb, slice_size, rows, cols, merge, token=IMAGE):
    _crop(ids, types, sizes, thumb, merge, token, IM_START, IM_END)
    for _ in range(rows):
        for _ in range(cols):
            _crop(ids, types, sizes, slice_size, merge, token, SL_START, SL_END)
        ids.append(NEWLINE)
        types.append(0)


def _text(ids, types, n):
    ids += [TEXT] * n
    types += [0] * n


def _hf_positions(ids, types, image_sizes, video_sizes, mode):
    config = SimpleNamespace(downsample_mode=mode, **MARKERS)
    fake = SimpleNamespace(config=config)
    for name in ("get_vision_position_ids", "_group_visual_frames"):
        setattr(fake, name, (lambda n: lambda *a, **k: getattr(mcpm47.MiniCPMV4_7Model, n)(fake, *a, **k))(name))
    fake._frame_end_idx = mcpm47.MiniCPMV4_7Model._frame_end_idx
    pos, delta = mcpm47.MiniCPMV4_7Model.get_rope_index(
        fake,
        torch.tensor(ids)[None],
        torch.tensor(types)[None],
        torch.tensor(image_sizes) if image_sizes else None,
        torch.tensor(video_sizes) if video_sizes else None,
        downsample_mode=mode,
    )
    return pos[:, 0].numpy(), int(delta.reshape(-1)[0])


def _case(name, merge):
    ids, types, images, videos = [], [], [], []
    _text(ids, types, 3)
    if name == "thumb_only":
        _image(ids, types, images, (8 * merge // 2, 12 * merge // 2), None, 0, 0, merge)
    elif name == "sliced":
        _image(ids, types, images, (8 * merge // 2, 12 * merge // 2), (4 * merge // 2, 6 * merge // 2), 2, 3, merge)
    elif name == "two_images":
        _image(ids, types, images, (4 * merge // 2, 4 * merge // 2), (2 * merge // 2, 2 * merge // 2), 1, 2, merge)
        _text(ids, types, 2)
        _image(ids, types, images, (6 * merge // 2, 2 * merge // 2), None, 0, 0, merge)
    elif name == "video":
        for _ in range(3):
            _text(ids, types, 1)  # timestamp text between frames
            _image(ids, types, videos, (4 * merge // 2, 6 * merge // 2), None, 0, 0, merge, token=VIDEO)
    elif name == "image_and_video":
        _image(ids, types, images, (4 * merge // 2, 4 * merge // 2), (2 * merge // 2, 2 * merge // 2), 2, 2, merge)
        _text(ids, types, 2)
        _image(ids, types, videos, (4 * merge // 2, 4 * merge // 2), None, 0, 0, merge, token=VIDEO)
    _text(ids, types, 4)
    return np.asarray(ids), np.asarray(types), images, videos


@pytest.mark.parametrize("mode,merge", [("16x", 4), ("4x", 2)])
@pytest.mark.parametrize("name", ["thumb_only", "sliced", "two_images", "video", "image_and_video"])
def test_canvas_positions_match_hf(name, mode, merge):
    ids, types, images, videos = _case(name, merge)
    ours, delta = canvas_positions(
        ids,
        IMAGE,
        VIDEO,
        (SL_START, SL_END, IM_START, IM_END, NEWLINE),
        np.asarray(images, dtype=np.int64).reshape(-1, 2),
        np.asarray(videos, dtype=np.int64).reshape(-1, 2),
        2 if mode == "4x" else 4,
    )
    ref, ref_delta = _hf_positions(ids.tolist(), types.tolist(), images, videos, mode)
    np.testing.assert_array_equal(ours, ref)
    assert delta == ref_delta
