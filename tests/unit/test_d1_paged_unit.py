"""d1's attention layouts on PagedAttention (src/engine/openvino/d1/paged.py): what each token reads under them is
d1's set attention exactly, and OpenVINO's PagedAttention computes it as dense attention under d1's mask does, on
OPENARC_TEST_DEVICE (CPU by default; GPU runs in f16)."""

import os

import numpy as np
import openvino as ov
import pytest

from src.engine.openvino.d1 import paged

# rows of (length, state length, question_ids), packed side by side: states shorter and longer than a block, ending
# on a block boundary, a lone question, questions of one token
SHAPES = [
    (30, 12, [-1] * 12 + [1] * 6 + [2] * 7 + [3] * 5),
    (80, 64, [-1] * 64 + [1] * 9 + [2] * 7),
    (41, 35, [-1] * 35 + [1] * 6),
    (70, 40, [-1] * 40 + [1] * 1 + [2] * 20 + [3] * 1 + [4] * 8),
]
OFFSETS = np.cumsum([0] + [length for length, _, _ in SHAPES])
TOKENS = int(OFFSETS[-1])
ROWS = [(int(offset), *shape) for offset, shape in zip(OFFSETS, SHAPES)]  # (offset, length, state, question_ids)


def set_mask(length: int, state: int, question_ids) -> np.ndarray:
    """d1's set attention over a row: `(q < state) | (k < state) | (question[q] == question[k])`."""
    q = np.arange(length)
    ids = np.asarray(question_ids)
    return (q[:, None] < state) | (q[None, :] < state) | (ids[:, None] == ids[None, :])


def window_mask(length: int, window: int) -> np.ndarray:
    distance = np.arange(length)[:, None] - np.arange(length)[None, :]
    return (distance >= 0) & (distance < window)


def pairs(mask: np.ndarray, base: int) -> set:
    return {(base + q, base + k) for q, k in zip(*np.nonzero(mask))}


@pytest.mark.parametrize("block_size", [4, 16, 32])
def test_set_layout_reads_what_set_attention_allows(block_size):
    layout = paged.layouts(ROWS, block_size)["set"]
    want = set().union(*(pairs(set_mask(*shape), offset) for offset, *shape in ROWS))
    assert paged.visible(layout) == want  # nothing across rows
    assert set(layout.kept) == set(range(TOKENS))  # every token's output read once, from a view that sees what it should
    assert all(layout.gather[at] == flat for flat, at in layout.kept.items())


@pytest.mark.parametrize("window", [5, 32, 256])
def test_window_layout_is_causal_within_the_window(window):
    layout = paged.layouts(ROWS, 16)["window"]
    want = set().union(*(pairs(window_mask(length, window), offset) for offset, length, _, _ in ROWS))
    assert paged.visible(layout, window) == want


def test_question_views_share_the_states_full_blocks():
    layout = paged.layouts([ROWS[1]], 32)["set"]
    begins = layout.block_indices_begins
    state_blocks = layout.block_indices[begins[0]:begins[1]]
    for v in range(1, len(begins) - 1):  # each question view: the state's two full blocks, then its own
        blocks = layout.block_indices[begins[v]:begins[v + 1]]
        assert blocks[:2] == state_blocks[:2] and not set(blocks[2:]) & set(state_blocks)
    assert layout.past_lens == [0, 64, 64]


def test_question_runs_split_the_questions_after_the_state():
    assert paged.question_runs(SHAPES[3][2], 40) == [(40, 41), (41, 61), (61, 62), (62, 70)]


# --------------------------------------------------------------------------- #
# OpenVINO's CPU PagedAttention against dense attention under the masks
# --------------------------------------------------------------------------- #

HEADS, KV_HEADS, HEAD_DIM, SLIDING = 4, 2, 16, 24
DEVICE = os.getenv("OPENARC_TEST_DEVICE", "CPU")
# CPU runs it in f32, exactly; other devices at their own precision (f16 on GPU)
PROPERTIES, TOLERANCE = (({"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"}, 2e-5)
                         if DEVICE.startswith("CPU") else ({"KV_CACHE_PRECISION": "f16"}, 5e-3))


def attention_graph(tmp_path, sliding_window: int):
    """One stand-in op over packed q, k, v and a layout, saved and read back as the engine reads an export."""
    import openvino.opset13 as ops

    def parameter(name, dtype, shape):
        return ops.parameter(shape, dtype, name=name)

    q = parameter("q", np.float32, [-1, HEADS * HEAD_DIM])
    k = parameter("k", np.float32, [-1, KV_HEADS * HEAD_DIM])
    v = parameter("v", np.float32, [-1, KV_HEADS * HEAD_DIM])
    caches = [parameter(name, np.float32, [-1, -1, -1, -1]) for name in ("key_cache", "value_cache")]
    controls = {name: parameter(name, np.int32, [] if name == "max_context_len" else [-1]) for name in paged.CONTROL}
    types = parameter("token_type_ids", np.int32, [-1]) if not sliding_window else None
    out = paged.paged_attention(q.output(0), k.output(0), v.output(0), *(c.output(0) for c in caches),
                                {n: p.output(0) for n, p in controls.items()},
                                types.output(0) if types is not None else None,
                                head_dim=HEAD_DIM, sliding_window=sliding_window)
    params = [q, k, v, *caches, *controls.values()] + ([types] if types is not None else [])
    ov.save_model(ov.Model([out], params), tmp_path / "attention.xml")
    core = ov.Core()
    model = paged.read_model(core, tmp_path / "attention.xml", KV_HEADS, HEAD_DIM)
    assert sum(op.get_type_name() == "PagedAttentionExtension" for op in model.get_ops()) == 1
    # the stand-in is cut from the inputs it shared: tools that walk consumers (NNCF) see only the real op
    assert {i.get_node().get_type_name() for p in model.get_parameters() for i in p.output(0).get_target_inputs()
            } == {"PagedAttentionExtension"}
    return core.compile_model(model, DEVICE, PROPERTIES)


def dense(q, k, v, mask):
    """Grouped-query attention of one row under a boolean mask: q [T, H, D], k and v [T, HK, D]."""
    k, v = (np.repeat(x, HEADS // KV_HEADS, axis=1) for x in (k, v))
    scores = np.einsum("qhd,khd->hqk", q, k) / np.sqrt(HEAD_DIM)
    scores = np.where(mask[None], scores, -np.inf)
    weights = np.exp(scores - scores.max(-1, keepdims=True))
    weights /= weights.sum(-1, keepdims=True)
    return np.einsum("hqk,khd->qhd", weights, v)


@pytest.mark.parametrize("kind", ["set", "window"])
def test_paged_attention_matches_dense_attention_under_the_mask(tmp_path, kind):
    compiled = attention_graph(tmp_path, SLIDING if kind == "window" else 0)
    block_size = compiled.input("value_cache").get_partial_shape()[2].get_length()
    rng = np.random.default_rng(0)
    q = rng.standard_normal((TOKENS, HEADS, HEAD_DIM), dtype=np.float32)
    k, v = (rng.standard_normal((TOKENS, KV_HEADS, HEAD_DIM), dtype=np.float32) for _ in range(2))
    layout = paged.layouts(ROWS, block_size)[kind]
    inputs = layout.inputs(TOKENS)
    gather = inputs.pop("gather")
    feed = {name: inputs[name] for name in paged.CONTROL}
    if kind == "set":
        feed["token_type_ids"] = inputs["token_type_ids"]
    # each cache as the device lays it out (GPU transposes the keys); every block read is written first
    caches = {name: ov.Tensor(port.get_element_type(), [layout.blocks, *(d.get_length() for d in
                                                                         list(port.get_partial_shape())[1:])])
              for name in ("key_cache", "value_cache") for port in [compiled.input(name)]}
    out = compiled({**feed, "q": q[gather].reshape(len(gather), -1), "k": k[gather].reshape(len(gather), -1),
                    "v": v[gather].reshape(len(gather), -1), **caches})[0]
    out = out[inputs["scatter"]].reshape(TOKENS, HEADS, HEAD_DIM)
    for offset, length, state, question_ids in ROWS:
        mask = set_mask(length, state, question_ids) if kind == "set" else window_mask(length, SLIDING)
        row = slice(offset, offset + length)
        np.testing.assert_allclose(out[row], dense(q[row], k[row], v[row], mask), atol=TOLERANCE)
