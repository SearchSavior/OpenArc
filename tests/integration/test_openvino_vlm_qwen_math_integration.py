"""Qwen-family preprocessing math (positions, rotary, interpolation), checked against Hugging Face transformers' own code."""

from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
qwen3_vl = pytest.importorskip("transformers.models.qwen3_vl.modeling_qwen3_vl")
vision_utils = pytest.importorskip("transformers.vision_utils")

from src.engine.openvino.vlm.errors import VisionInputError  # noqa: E402
from src.engine.openvino.vlm.preprocess.qwen import (  # noqa: E402
    block_attention_mask,
    interpolation_indices_and_weights,
    merge_order,
    mrope_positions,
    rotary_pos_emb,
)

MERGE = 2
GRIDS = [
    [(1, 4, 6)],
    [(1, 8, 8)],
    [(2, 6, 10), (1, 4, 4)],
    [(1, 16, 2), (3, 2, 14)],
]


TABLE_SIDE = 7  # non-power-of-two table: exercises the interpolation rounding
HEAD_DIM = 16


@pytest.mark.parametrize("grids", GRIDS)
def test_position_interpolation_matches_hf(grids):
    """Bilinear position-table lookup (align_corners) in merge-block order, as the Qwen3-VL vision tower does."""
    table = np.random.default_rng(0).standard_normal((TABLE_SIDE * TABLE_SIDE, 24)).astype(np.float32)
    indices, weights = interpolation_indices_and_weights(grids, TABLE_SIDE)
    ours = np.einsum("cn,cnd->nd", weights, table[indices])[merge_order(grids, MERGE)]
    ref_idx, ref_w = vision_utils.get_vision_interpolation_indices_and_weights(
        torch.tensor(grids), num_grid_per_side=TABLE_SIDE, mode="bilinear", align_corners=True, spatial_merge_size=MERGE
    )
    ref = (torch.from_numpy(table)[ref_idx] * ref_w[:, :, None]).sum(1).numpy()
    np.testing.assert_allclose(ours, ref, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("grids", GRIDS)
def test_rotary_matches_hf(grids):
    """Vision rotary angles: HF's axial rope (head_dim // 2 spatial dims) over merge-ordered (row, col) ids."""
    spatial = HEAD_DIM // 2
    inv_freq = 1.0 / (10000.0 ** (torch.arange(0, spatial, 2, dtype=torch.float) / spatial))
    position_ids = vision_utils.get_vision_position_ids(torch.tensor(grids), MERGE)
    ref = (position_ids[..., None].float() * inv_freq).flatten(1).numpy()
    np.testing.assert_allclose(rotary_pos_emb(grids, MERGE, spatial), ref, rtol=1e-6, atol=1e-6)


def test_merge_order_is_a_block_permutation():
    grids = [(2, 4, 6), (1, 2, 2)]
    order = merge_order(grids, MERGE)
    assert sorted(order.tolist()) == list(range(2 * 4 * 6 + 4))
    # The first merge block of the first frame is the 2x2 top-left corner in raster order.
    assert order[:4].tolist() == [0, 1, 6, 7]
    # The second grid starts after every patch of the first.
    assert order[48:].tolist() == [48, 49, 50, 51]
    with pytest.raises(VisionInputError):
        merge_order([(1, 3, 4)], MERGE)


def test_block_attention_mask_is_per_frame():
    mask = block_attention_mask([(2, 2, 2), (1, 2, 4)])
    assert mask.shape == (1, 16, 16)
    blocks = [(0, 4), (4, 8), (8, 16)]
    for a, (s0, e0) in enumerate(blocks):
        for b, (s1, e1) in enumerate(blocks):
            expected = 0.0 if a == b else -np.inf
            assert np.all(mask[0, s0:e0, s1:e1] == expected)


# ------------------------------------------------------------------------------------------- M-RoPE
IMAGE, VIDEO, TEXT = 151655, 151656, 7


def _prompt(segments):
    ids, types = [], []
    for kind, count in segments:
        token = {"text": TEXT, "image": IMAGE, "video": VIDEO}[kind]
        ids += [token] * count
        types += [{"text": 0, "image": 1, "video": 2}[kind]] * count
    return np.asarray(ids), np.asarray(types)


def _hf_rope_index(ids, types, image_grids, video_grids):
    config = SimpleNamespace(
        vision_config=SimpleNamespace(spatial_merge_size=MERGE),
        image_token_id=IMAGE,
        video_token_id=VIDEO,
        vision_start_token_id=151652,
    )
    fake = SimpleNamespace(config=config)
    fake.get_vision_position_ids = lambda *a, **k: qwen3_vl.Qwen3VLModel.get_vision_position_ids(fake, *a, **k)
    pos, delta = qwen3_vl.Qwen3VLModel.get_rope_index(
        fake,
        torch.tensor(ids)[None],
        torch.tensor(types)[None],
        torch.tensor(image_grids) if image_grids else None,
        torch.tensor(video_grids) if video_grids else None,
    )
    return pos[:, 0].numpy(), int(delta.reshape(-1)[0])


CASES = [
    ([("text", 3), ("image", 6), ("text", 4)], [(1, 4, 6)], []),
    ([("text", 2), ("image", 4), ("text", 1), ("image", 15), ("text", 2)], [(1, 4, 4), (1, 6, 10)], []),
    # A video's frames are separated by timestamp text, each frame its own run.
    ([("text", 1), ("video", 4), ("text", 2), ("video", 4), ("text", 3)], [], [(2, 4, 4)]),
    ([("text", 1), ("image", 4), ("text", 1), ("video", 6), ("text", 1), ("video", 6), ("text", 1)], [(1, 4, 4)], [(2, 4, 6)]),
]


@pytest.mark.parametrize("segments,image_grids,video_grids", CASES)
def test_mrope_positions_match_hf(segments, image_grids, video_grids):
    ids, types = _prompt(segments)
    ours, delta = mrope_positions(ids, IMAGE, VIDEO, image_grids, video_grids, MERGE)
    ref, ref_delta = _hf_rope_index(ids, types, image_grids, video_grids)
    np.testing.assert_array_equal(ours, ref)
    assert delta == ref_delta


def test_mrope_rejects_placeholder_mismatch():
    ids, _ = _prompt([("text", 1), ("image", 6)])
    with pytest.raises(VisionInputError):
        mrope_positions(ids, IMAGE, VIDEO, [(1, 4, 4)], [], MERGE)
    with pytest.raises(VisionInputError):
        mrope_positions(ids, IMAGE, VIDEO, [(1, 4, 6), (1, 4, 4)], [], MERGE)
