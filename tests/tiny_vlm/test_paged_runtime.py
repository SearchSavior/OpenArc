"""The paged-attention graph transformation, cache layout, memory reservation and allocation, on every tiny IR.

Each test reads the fixture's ``openvino_language_model.xml`` and runs it through the same path the server does
(``prepare_model_for_paged_attention`` -> compile -> ``CacheLayout`` -> ``plan_reservation`` -> ``PagedCache``). The
expectations are written out per model from the tiny configs (``tests/tiny_vlm/build_fixtures.py``), so a change in
the transformation, in the plugin's cache layout or in the reservation arithmetic shows up here by name.

The cache is reserved once, at load, for ``max_model_len`` tokens; requests never allocate. Numeric tests compare
the runtime against itself: one sequence on a large reservation is the reference, and the reservation's size,
chunking the prefill, reusing the cache for a second sequence or quantizing it must not change it (exactly, where
the same kernels see the same blocks). ``test_tiny_vlm.py`` holds the reference to torch.

GPU paths are in ``test_paged_runtime_gpu.py`` (``-m gpu``, skipped without a GPU).

Opt-in like the rest of ``tests/tiny_vlm``::

    pytest tests/tiny_vlm/test_paged_runtime.py
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np
import openvino as ov
import pytest

from build_fixtures import TINY_MODELS, fixtures_dir
from media import request

from src.engine.openvino.vlm.ir import ir_path
from src.engine.openvino.vlm.errors import ContextLengthError
from src.engine.openvino.vlm.kv_cache import GIB, CacheMemoryError, DeviceMemory, derive_max_model_len
from src.engine.openvino.vlm.paged import PagedLanguageModel, PagedStep, _find_lm_head, prepare_model_for_paged_attention
from src.engine.openvino.vlm.pipeline import VLMPipeline
from src.engine.openvino.vlm.preprocess.media import Video

ROOT = fixtures_dir()
CPU_BLOCK_SIZE = 32  # the CPU plugin's choice, read off every compiled value cache
PLENTY = DeviceMemory(64 * GIB)
MAX_LEN = 4096  # what the tests reserve unless they say otherwise (capped at the tiny config's own limit)
F32 = {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": "f32"}
MODELS = tuple(TINY_MODELS)
HYBRID = ("qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_exp", "qwen4_moe", "minicpmv4_6", "minicpmv4_7", "minicpm_ocr", "lfm3_vl", "lfm3_omni")
QSA = ("qwen4", "qwen4_exp", "qwen4_moe")

# ------------------------------------------------------------------------------------------ expectations
#: Paged ops left by ``SDPAToPagedAttention``, from each tiny config's layer types. Gemma 4 shares the KV of its last
#: layer (three attention ops, two caches); the Qwen4 experimental / MoE exports add an n-gram conv.
PAGED_OPS = {
    "qwen3_vl": {"PagedAttentionExtension": 2},
    "qwen3_5": {"PagedAttentionExtension": 1, "PagedCausalConv1D": 3, "PagedGatedDeltaNet": 3},
    "qwen3_5_moe": {"PagedAttentionExtension": 1, "PagedCausalConv1D": 3, "PagedGatedDeltaNet": 3},
    "qwen4": {"PagedSparseAttention": 2, "PagedQSAIndexer": 2, "PagedCausalConv1D": 6, "PagedGatedDeltaNet": 6},
    "qwen4_exp": {"PagedSparseAttention": 2, "PagedQSAIndexer": 2, "PagedCausalConv1D": 7, "PagedGatedDeltaNet": 6},
    "qwen4_moe": {"PagedSparseAttention": 2, "PagedQSAIndexer": 2, "PagedCausalConv1D": 7, "PagedGatedDeltaNet": 6},
    "gemma4": {"PagedAttentionExtension": 3},
    "muse_glimmer": {"PagedAttentionExtension": 4},
    "minicpmv4_6": {"PagedAttentionExtension": 1, "PagedCausalConv1D": 1, "PagedGatedDeltaNet": 1},
    "minicpmv4_7": {"PagedAttentionExtension": 1, "PagedCausalConv1D": 3, "PagedGatedDeltaNet": 3},
    "minicpm_ocr": {"PagedAttentionExtension": 1, "PagedCausalConv1D": 3, "PagedGatedDeltaNet": 3},
    "minicpmv": {"PagedAttentionExtension": 2},
    "minicpmv4_5": {"PagedAttentionExtension": 2},
    "minicpmo": {"PagedAttentionExtension": 1},
    "lfm3_vl": {"PagedAttentionExtension": 3, "PagedCausalConv1D": 4},
    "lfm3_omni": {"PagedAttentionExtension": 3, "PagedCausalConv1D": 4},
}

#: f32 cache inputs: (prefix, shape of one block / one row) -> count. KV blocks are [kv_heads, 32 tokens, head_dim];
#: QSA index caches are [1, 32, index_dim], [blocks_per_rope=8, 32] and [1, 8, index_dim]; conv tables
#: [channels, kernel - 1]; gated-delta tables [heads, key_dim, value_dim].
CACHES = {
    "qwen3_vl": {("key_cache", (4, 32, 32)): 2, ("value_cache", (4, 32, 32)): 2},
    "qwen3_5": {("key_cache", (1, 32, 16)): 1, ("value_cache", (1, 32, 16)): 1, ("conv_state_table", (96, 4)): 3, ("gated_delta_state_table", (2, 16, 16)): 3},
    "qwen4": {
        ("key_cache", (2, 32, 64)): 2,
        ("value_cache", (2, 32, 64)): 2,
        ("index_key_cache", (1, 32, 16)): 2,
        ("index_block_rope_cache", (8, 32)): 2,
        ("block_index_keys_cache", (1, 8, 16)): 2,
        ("conv_state_table", (80, 4)): 6,
        ("gated_delta_state_table", (6, 8, 8)): 6,
    },
    "gemma4": {("key_cache", (1, 32, 8)): 1, ("value_cache", (1, 32, 8)): 1, ("key_cache", (1, 32, 16)): 1, ("value_cache", (1, 32, 16)): 1},
    "muse_glimmer": {("key_cache", (2, 32, 16)): 4, ("value_cache", (2, 32, 16)): 4},
    "minicpmv4_6": {("key_cache", (2, 32, 32)): 1, ("value_cache", (2, 32, 32)): 1, ("conv_state_table", (256, 2)): 1, ("gated_delta_state_table", (8, 16, 16)): 1},
    "minicpmv4_7": {("key_cache", (1, 32, 32)): 1, ("value_cache", (1, 32, 32)): 1, ("conv_state_table", (64, 4)): 3, ("gated_delta_state_table", (4, 8, 8)): 3},
    "minicpmv": {("key_cache", (2, 32, 128)): 2, ("value_cache", (2, 32, 128)): 2},
    "minicpmv4_5": {("key_cache", (1, 32, 32)): 2, ("value_cache", (1, 32, 32)): 2},
    "minicpmo": {("key_cache", (4, 32, 6)): 1, ("value_cache", (4, 32, 6)): 1},
    "lfm3_vl": {("key_cache", (2, 32, 8)): 3, ("value_cache", (2, 32, 8)): 3, ("conv_state_table", (16, 7)): 4},
}
CACHES["qwen3_5_moe"] = CACHES["qwen3_5"]
CACHES["qwen4_exp"] = {**CACHES["qwen4"], ("conv_state_table", (512, 10)): 1}
CACHES["qwen4_moe"] = CACHES["qwen4_exp"]
CACHES["minicpm_ocr"] = CACHES["minicpmv4_7"]
CACHES["lfm3_omni"] = CACHES["lfm3_vl"]

#: Hand-computed bytes of one KV block and of one sequence's linear-attention row at f32 (4 bytes an element).
KV_BLOCK_BYTES = {
    "qwen3_vl": 2 * 2 * 4 * 32 * 32 * 4,  # 2 layers x (K, V) x 4 heads x 32 tokens x 32 dims
    "qwen3_5": 2 * 1 * 32 * 16 * 4,
    "qwen4": 2 * (2 * 2 * 32 * 64 + 32 * 16 + 8 * 32 + 8 * 16) * 4,  # 2 indexed layers x (K + V + 3 QSA caches)
    "gemma4": 2 * 32 * (8 + 16) * 4,  # sliding layer head_dim 8, full layer 16; the third layer reuses the second
    "muse_glimmer": 4 * 2 * 2 * 32 * 16 * 4,
    "minicpmv4_6": 2 * 2 * 32 * 32 * 4,
    "minicpmv4_7": 2 * 32 * 32 * 4,
    "minicpmv": 2 * 2 * 2 * 32 * 128 * 4,
    "minicpmv4_5": 2 * 2 * 32 * 32 * 4,
    "minicpmo": 2 * 4 * 32 * 6 * 4,
    "lfm3_vl": 3 * 2 * 2 * 32 * 8 * 4,
}
LA_ROW_BYTES = {
    "qwen3_5": 3 * (96 * 4 + 2 * 16 * 16) * 4,
    "qwen4": 6 * (80 * 4 + 6 * 8 * 8) * 4,
    "qwen4_exp": 6 * (80 * 4 + 6 * 8 * 8) * 4 + 512 * 10 * 4,
    "minicpmv4_6": (256 * 2 + 8 * 16 * 16) * 4,
    "minicpmv4_7": 3 * (64 * 4 + 4 * 8 * 8) * 4,
    "lfm3_vl": 4 * 16 * 7 * 4,
}
for alias, source in (("qwen3_5_moe", "qwen3_5"), ("qwen4_exp", "qwen4"), ("qwen4_moe", "qwen4"), ("minicpm_ocr", "minicpmv4_7"), ("lfm3_omni", "lfm3_vl")):
    KV_BLOCK_BYTES[alias] = KV_BLOCK_BYTES[source]
LA_ROW_BYTES["qwen3_5_moe"] = LA_ROW_BYTES["qwen3_5"]
LA_ROW_BYTES["qwen4_moe"] = LA_ROW_BYTES["qwen4_exp"]
LA_ROW_BYTES["minicpm_ocr"] = LA_ROW_BYTES["minicpmv4_7"]
LA_ROW_BYTES["lfm3_omni"] = LA_ROW_BYTES["lfm3_vl"]

#: Inputs beyond the core paged inputs: what the embedder must fill.
EXTRA_INPUTS = {m: set() for m in MODELS}
EXTRA_INPUTS.update(
    {
        "qwen3_vl": {"deepstack_visual_embeds", "visual_pos_masks"},
        "gemma4": {"per_layer_inputs"},
        "qwen4_exp": {"ngram_embeddings"},
        "qwen4_moe": {"ngram_embeddings"},
    }
)
#: Whether the hybrid export's paged kernels read the linear-attention row at ``past_len=0`` (observed: MiniCPM-V 4.6's
#: start from zero by themselves, the others carry a stale row into the new sequence unless it is zeroed).
READS_STALE_ROW = {m: True for m in HYBRID}
READS_STALE_ROW["minicpmv4_6"] = False
#: M-RoPE models take [3, T] positions.
POSITION_RANK = {m: 1 for m in MODELS}
POSITION_RANK.update({m: 2 for m in ("qwen3_vl", "qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_exp", "qwen4_moe", "minicpmv4_7", "minicpm_ocr")})

LONG_TEXT = (
    "Describe, step by step and in plain words, how a paged attention cache stores the keys and values of a long "
    "conversation in fixed-size blocks, why the blocks are allocated on demand, what happens when a request grows "
    "past its reservation, and how the linear attention state of a hybrid model is kept apart from the blocks. "
    "Then list three ways the cache could be tested on a laptop without a discrete accelerator."
)
PREFILL = 70  # three blocks, the last one partial
DECODE = 6


# ------------------------------------------------------------------------------------------ fixtures
def _ov_dir(model: str) -> Path:
    path = ROOT / "ov" / model
    if not (path / "openvino_language_model.xml").exists():
        pytest.skip(f"tiny fixture {model} not built (python tests/tiny_vlm/build_fixtures.py {model})")
    return path


@lru_cache(maxsize=None)
def _core() -> ov.Core:
    return ov.Core()


def _read(model: str) -> ov.Model:
    return _core().read_model(ir_path(_ov_dir(model), "language"))


def _paged(model: str) -> ov.Model:
    return prepare_model_for_paged_attention(_read(model))


@lru_cache(maxsize=None)
def _model_max_len(model: str) -> int:
    return derive_max_model_len(json.loads((_ov_dir(model) / "config.json").read_text(encoding="utf-8")))


def _max_len(model: str) -> int:
    return min(MAX_LEN, _model_max_len(model))


def _lm(model: str, kv: str = "f32", max_model_len: int | None = None, memory: DeviceMemory = PLENTY, fit: bool = False) -> PagedLanguageModel:
    """A freshly compiled paged language model (each owns its cache)."""
    properties = {"INFERENCE_PRECISION_HINT": "f32", "KV_CACHE_PRECISION": kv}
    return PagedLanguageModel(
        _read(model), _core(), "CPU", properties, max_model_len=max_model_len or _max_len(model), fit_to_memory=fit, memory=lambda: memory
    )


_PIPELINES: dict = {}


def _pipe(model: str) -> VLMPipeline:
    """The embedder side of a fixture (and a language model reserved for ``MAX_LEN``), shared across tests."""
    if model not in _PIPELINES:
        _PIPELINES[model] = VLMPipeline(_ov_dir(model), "CPU", F32, max_model_len=_max_len(model), core=_core())
    return _PIPELINES[model]


@lru_cache(maxsize=None)
def _prepared(model: str, mode: str):
    pipe = _pipe(model)
    if mode == "text":
        return pipe.prepare([{"role": "user", "content": LONG_TEXT}])
    messages, images, videos, metadata, _ = request(mode)
    return pipe.prepare(messages, images=images, videos=[Video.of(v, m) for v, m in zip(videos, metadata or [])])


def _embedded(model: str, mode: str = "text"):
    """A fresh embedding of the fixture's prompt (decoding advances per-sequence state such as the n-gram history)."""
    prompt = _pipe(model).embed(_prepared(model, mode))
    if mode == "text":
        assert len(prompt) >= PREFILL, f"{model}: the text prompt has only {len(prompt)} tokens"
    return prompt


def _decode_ids(model: str) -> np.ndarray:
    """Fixed token ids to decode, so two runs feed the same tokens whatever their logits say."""
    ids = _prepared(model, "text").input_ids
    return np.asarray(ids[1 : DECODE + 1], dtype=np.int64)


def _run(lm: PagedLanguageModel, model: str, prefill: int = PREFILL, chunk: int | None = None, decode: int = DECODE, mode: str = "text"):
    """Prefill ``prefill`` prompt tokens (in ``chunk``-token steps; all of the prompt for 0), then decode fixed ids:
    the prefill's last logits and each decode step's, stacked."""
    prompt = _embedded(model, mode)
    prefill = min(prefill, len(prompt)) if prefill else len(prompt)
    chunk = chunk or prefill
    for begin in range(0, prefill, chunk):
        last = lm.forward(prompt.step(begin, min(prefill, begin + chunk)), past_len=begin)[-1]
    rows = [last]
    past = prefill
    for token in _decode_ids(model)[:decode]:
        rows.append(lm.forward(_pipe(model).embedder.decode_step(prompt, np.array([token]), past), past_len=past)[-1])
        past += 1
    return np.stack(rows)


def _bound(lm: PagedLanguageModel, name: str) -> ov.Tensor:
    return lm.request.get_tensor(lm._ports[name])


def _cache_counter(layout) -> Counter:
    return Counter((c.name.split(".")[0], c.row_shape) for c in layout.block_caches + layout.tables)


@pytest.fixture(params=MODELS)
def model(request) -> str:
    _ov_dir(request.param)
    return request.param


# ------------------------------------------------------------------------------------------ transformation
def test_every_fixture_has_expectations():
    for table in (PAGED_OPS, CACHES, KV_BLOCK_BYTES, EXTRA_INPUTS, POSITION_RANK):
        assert set(table) == set(MODELS)
    assert set(LA_ROW_BYTES) == set(HYBRID)


def test_the_export_is_stateful(model):
    """The optimum-intel IR holds its caches in ReadValue / Assign pairs; that is what the transformation removes."""
    ir = _read(model)
    ops = Counter(op.get_type_name() for op in ir.get_ordered_ops())
    assert ops["ReadValue"] > 0 and ops["Assign"] == ops["ReadValue"]
    assert ir.get_variables()
    assert not any(t.startswith("Paged") for t in ops)


def test_transformation_leaves_no_state(model):
    ir = _paged(model)
    ops = Counter(op.get_type_name() for op in ir.get_ordered_ops())
    for stateful in ("ReadValue", "Assign", "ScaledDotProductAttention"):
        assert ops[stateful] == 0, f"{model}: {stateful} left after the transformation"
    assert not ir.get_sinks()  # the variables stay registered on the model, but nothing reads or writes them


def test_transformation_emits_the_paged_ops(model):
    ops = Counter(op.get_type_name() for op in _paged(model).get_ordered_ops())
    assert {k: v for k, v in ops.items() if k.startswith("Paged")} == PAGED_OPS[model]


def test_transformation_adds_the_paged_inputs(model):
    names = set().union(*(p.get_names() for p in _paged(model).inputs))
    core = {"inputs_embeds", "position_ids", "past_lens", "subsequence_begins", "block_indices", "block_indices_begins", "max_context_len", "sampled_tokens_indices"}
    assert core <= names
    assert ("score_aggregation_window" in names) == (model not in QSA)
    assert "input_ids" not in names and "attention_mask" not in names and "beam_idx" not in names
    la = {"la.block_indices", "la.block_indices_begins", "la.past_lens", "la.cache_interval"}
    assert (la <= names) == (model in HYBRID)
    if model not in HYBRID:
        assert not any(n.startswith("la.") for n in names)


def test_cache_inputs_are_numbered_from_zero(model):
    names = set().union(*(p.get_names() for p in _paged(model).inputs))
    by_prefix: dict = {}
    for name in names:
        match = re.fullmatch(r"(.*(?:cache|_table))\.(\d+)", name)
        if match:
            by_prefix.setdefault(match.group(1), []).append(int(match.group(2)))
    expected = Counter()
    for (prefix, _), count in CACHES[model].items():
        expected[prefix] += count
    assert {p: len(v) for p, v in by_prefix.items()} == dict(expected)
    for prefix, indices in by_prefix.items():
        assert sorted(indices) == list(range(len(indices))), f"{model}: {prefix} indices {sorted(indices)}"
    assert len(by_prefix["key_cache"]) == len(by_prefix["value_cache"])


def test_cache_inputs_are_dynamic_until_compiled(model):
    """The plugin picks the cache layout (block size, quantization) at compile time; the transformed model leaves
    every cache dimension open."""
    for port in _paged(model).inputs:
        if re.fullmatch(r".*(cache|_table)\.\d+", port.get_any_name()):
            assert port.get_partial_shape()[0].is_dynamic


def test_sampled_token_gather_feeds_the_lm_head(model):
    ir = _read(model)
    assert _find_lm_head(ir)[0] is not None, f"{model}: no LM-head MatMul found"
    prepare_model_for_paged_attention(ir)
    (param,) = [p for p in ir.get_parameters() if "sampled_tokens_indices" in p.output(0).get_names()]
    assert param.get_element_type() == ov.Type.i64
    (gather,) = [t.get_node() for t in param.output(0).get_target_inputs()]
    assert gather.get_type_name() == "Gather"
    assert int(gather.input_value(2).get_node().get_vector()[0]) == 0  # all tokens sit on the batch axis after PA
    consumers = [t.get_node() for t in gather.output(0).get_target_inputs()]
    assert consumers and all(c.get_type_name() == "MatMul" for c in consumers)
    assert _find_lm_head(ir)[0] is consumers[0]


def test_extra_inputs_are_what_the_embedder_fills(model):
    lm = _lm(model)
    assert lm.extra_input_names == EXTRA_INPUTS[model]
    assert lm.position_rank == POSITION_RANK[model]
    assert bool(lm._la_groups) == (model in HYBRID)
    if model in HYBRID:
        assert [g.prefix for g in lm._la_groups] == ["la."]


def test_aliased_position_ports_are_bound_once(model):
    """LFM3's positions port carries ``position_ids`` and ``query_positions``; neither is an extra input."""
    lm = _lm(model)
    names = lm._ports["position_ids"].get_names()
    if model.startswith("lfm3"):
        assert "query_positions" in names
    assert not (names & lm.extra_input_names)


# ------------------------------------------------------------------------------------------ layout
def test_compiled_cache_layout(model):
    lm = _lm(model)
    layout = lm.layout
    assert layout.block_size == lm.block_size == CPU_BLOCK_SIZE
    assert _cache_counter(layout) == Counter(CACHES[model])
    assert all(c.element_type == ov.Type.f32 for c in layout.block_caches + layout.tables)
    for cache in layout.block_caches:
        if cache.name.startswith(("key_cache.", "value_cache.", "index_key_cache.")):
            assert cache.row_shape[1] == CPU_BLOCK_SIZE
    assert len(layout.block_caches) + len(layout.tables) == sum(CACHES[model].values())


def test_block_and_row_bytes(model):
    layout = _lm(model).layout
    assert layout.kv_block_bytes == KV_BLOCK_BYTES[model]
    assert layout.la_row_bytes == LA_ROW_BYTES.get(model, 0)
    assert layout.bytes_for(3 * CPU_BLOCK_SIZE) == layout.bytes_for(2 * CPU_BLOCK_SIZE + 1) == 3 * KV_BLOCK_BYTES[model] + LA_ROW_BYTES.get(model, 0)


def _pointers(lm: PagedLanguageModel) -> dict:
    return {n: t.data.ctypes.data for n, t in {**lm.cache.caches, **lm.cache.tables}.items()}


# ------------------------------------------------------------------------------------------ reservation
@pytest.mark.parametrize("max_model_len", [1, CPU_BLOCK_SIZE, CPU_BLOCK_SIZE + 1, 500])
def test_the_cache_is_reserved_at_load_for_max_model_len(model, max_model_len):
    lm = _lm(model, max_model_len=max_model_len)
    blocks = math.ceil(max_model_len / CPU_BLOCK_SIZE)
    assert lm.max_model_len == max_model_len
    assert lm.num_blocks == blocks
    assert lm.cache.capacity_tokens == blocks * CPU_BLOCK_SIZE
    for cache in lm.layout.block_caches:
        bound = _bound(lm, cache.name)
        assert list(bound.get_shape()) == [blocks, *cache.row_shape]
        assert bound.get_element_type() == cache.element_type
        assert bound.get_byte_size() == blocks * cache.row_bytes
        assert bound.data.ctypes.data == lm.cache.caches[cache.name].data.ctypes.data
    for table in lm.layout.tables:
        bound = _bound(lm, table.name)
        assert list(bound.get_shape()) == [1, *table.row_shape]
        assert bound.get_byte_size() == table.row_bytes
    assert lm.cache.allocated_bytes == blocks * KV_BLOCK_BYTES[model] + LA_ROW_BYTES.get(model, 0)
    assert lm.cache.allocated_bytes == lm.layout.bytes_for(max_model_len)


def test_the_reservation_must_fit_in_free_memory(model):
    exact = DeviceMemory(5 * KV_BLOCK_BYTES[model] + LA_ROW_BYTES.get(model, 0))
    assert _lm(model, max_model_len=5 * CPU_BLOCK_SIZE, memory=exact).num_blocks == 5
    short = DeviceMemory(exact.free_bytes - 1)
    with pytest.raises(CacheMemoryError, match=f"max_model_len={5 * CPU_BLOCK_SIZE}.*estimated maximum model length is {4 * CPU_BLOCK_SIZE}"):
        _lm(model, max_model_len=5 * CPU_BLOCK_SIZE, memory=short)


def test_the_linear_attention_row_comes_out_of_memory_first(model):
    if model not in HYBRID:
        pytest.skip("no linear-attention state")
    memory = DeviceMemory(5 * KV_BLOCK_BYTES[model] + LA_ROW_BYTES[model] - 1)
    assert _lm(model, max_model_len=10**6, memory=memory, fit=True).max_model_len == 4 * CPU_BLOCK_SIZE


def test_auto_reserves_what_fits(model):
    memory = DeviceMemory(7 * KV_BLOCK_BYTES[model] + LA_ROW_BYTES.get(model, 0))
    lm = _lm(model, max_model_len=_model_max_len(model), memory=memory, fit=True)
    assert lm.max_model_len == 7 * CPU_BLOCK_SIZE and lm.num_blocks == 7
    assert _lm(model, max_model_len=100, memory=memory, fit=True).max_model_len == 100  # never more than asked


def test_the_default_probe_measures_free_host_memory(model):
    """Without a test probe, a reservation larger than the machine fails the load with an estimate."""
    with pytest.raises(CacheMemoryError, match="estimated maximum model length"):
        PagedLanguageModel(_read(model), _core(), "CPU", F32, max_model_len=2**40)


def test_requests_never_allocate(model):
    lm = _lm(model)
    pointers = _pointers(lm)
    _run(lm, model)
    _run(lm, model, mode="image", prefill=0, decode=2)
    assert _pointers(lm) == pointers


def test_a_sequence_may_fill_the_reservation_exactly(model):
    lm = _lm(model, max_model_len=2 * CPU_BLOCK_SIZE)
    _run(lm, model, prefill=2 * CPU_BLOCK_SIZE - DECODE, decode=DECODE)  # 64 tokens cached, the last one included
    with pytest.raises(ContextLengthError, match="65 tokens exceed max_model_len=64"):
        _run(lm, model, prefill=2 * CPU_BLOCK_SIZE - DECODE + 1, decode=DECODE)
    with pytest.raises(ContextLengthError):
        _run(lm, model, prefill=2 * CPU_BLOCK_SIZE + 1, decode=0)


def test_max_model_len_need_not_be_whole_blocks(model):
    lm = _lm(model, max_model_len=40)
    assert lm.num_blocks == 2
    _run(lm, model, prefill=34, decode=DECODE)
    with pytest.raises(ContextLengthError):
        _run(lm, model, prefill=35, decode=DECODE)


# ------------------------------------------------------------------------------------------ numerics
@lru_cache(maxsize=None)
def _reference(model: str, kv: str = "f32", mode: str = "text", prefill: int = PREFILL, chunk: int | None = None) -> np.ndarray:
    """One sequence on a large reservation."""
    return _run(_lm(model, kv), model, prefill=prefill, chunk=chunk, mode=mode)


def test_logits_are_finite(model):
    reference = _reference(model)
    assert reference.shape == (1 + DECODE, _lm(model, max_model_len=1).vocab_size)
    assert np.isfinite(reference).all()


@pytest.mark.parametrize("max_model_len", [PREFILL + DECODE, CPU_BLOCK_SIZE * 3 + 1])
def test_the_reservation_size_does_not_change_the_result(model, max_model_len):
    """Blocks are addressed by index: a small cache and a large one hold the sequence alike."""
    np.testing.assert_array_equal(_run(_lm(model, max_model_len=max_model_len), model), _reference(model))


def test_decoding_across_a_block_edge(model):
    """A prompt two tokens short of a block edge, then decoding past it."""
    prefill = CPU_BLOCK_SIZE - 2
    lm = _lm(model, max_model_len=prefill + DECODE)
    assert lm.num_blocks == 2
    np.testing.assert_array_equal(_run(lm, model, prefill=prefill), _reference(model, prefill=prefill))


@pytest.mark.parametrize("chunk", [1, 7, CPU_BLOCK_SIZE, CPU_BLOCK_SIZE + 1])
def test_chunked_prefill_matches_one_step(model, chunk):
    np.testing.assert_allclose(_run(_lm(model), model, chunk=chunk), _reference(model), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize("chunk", [5, CPU_BLOCK_SIZE + 1])
def test_chunked_prefill_through_media(model, chunk):
    """Chunks that cut through image tokens (deepstack rows, visual masks, M-RoPE positions sliced per chunk)."""
    reference = _reference(model, mode="image", prefill=0)
    np.testing.assert_allclose(_run(_lm(model), model, prefill=0, chunk=chunk, mode="image"), reference, rtol=1e-4, atol=1e-4)


def test_a_reused_cache_starts_each_sequence_clean(model):
    """``past_len=0`` starts a new sequence in the same blocks; hybrid models zero their linear-attention row."""
    lm = _lm(model)
    _run(lm, model, mode="image", prefill=0, decode=2)
    np.testing.assert_array_equal(_run(lm, model), _reference(model))


def test_a_stale_linear_attention_row(model):
    """Without the zeroing above, a row left over from another sequence leaks into the next where the kernels read
    it (``READS_STALE_ROW``)."""
    if model not in HYBRID:
        pytest.skip("no linear-attention state")
    lm = _lm(model)
    _run(lm, model, decode=0)
    zero_tables = lm.cache.zero_tables
    lm.cache.zero_tables = lambda: None
    try:
        stale = _run(lm, model)
    finally:
        lm.cache.zero_tables = zero_tables
    assert (not np.allclose(stale, _reference(model), rtol=1e-4, atol=1e-4)) == READS_STALE_ROW[model]


@pytest.mark.parametrize("sampled", [1, 4, PREFILL])
def test_sampled_rows_are_the_prefix_logits(model, sampled):
    """``sampled_tokens_indices`` selects the last ``num_sampled`` tokens before the LM head."""
    lm = _lm(model)
    prompt = _embedded(model)
    logits = lm.forward(prompt.step(0, PREFILL), past_len=0, num_sampled=sampled)
    assert logits.shape == (sampled, lm.vocab_size)
    single = _lm(model)
    for row, end in zip(logits[-3:], range(PREFILL - min(3, sampled) + 1, PREFILL + 1)):
        prefix = single.forward(prompt.step(0, end), past_len=0)[-1]
        np.testing.assert_allclose(row, prefix, rtol=1e-4, atol=1e-4)


# ------------------------------------------------------------------------------------------ KV precisions
def _quantized_shape(prefix: str, shape: tuple, kv: str) -> tuple:
    """The CPU plugin packs a per-channel key scale / zero point (8 bytes) into the token axis and a per-token value
    scale / zero point into the head axis."""
    if kv in ("f32", "f16") or prefix not in ("key_cache", "value_cache"):
        return shape
    extra = 8 * 8 // {"u8": 8, "u4": 4}[kv]
    heads, tokens, dim = shape
    return (heads, tokens + extra, dim) if prefix == "key_cache" else (heads, tokens, dim + extra)


@pytest.mark.parametrize("kv", ["f16", "u8", "u4"])
def test_kv_precision_layout(model, kv):
    lm = _lm(model, kv)
    element = {"f16": ov.Type.f16, "u8": ov.Type.u8, "u4": ov.Type.u4}[kv]
    expected = Counter({(p, _quantized_shape(p, s, kv)): n for (p, s), n in CACHES[model].items()})
    assert _cache_counter(lm.layout) == expected
    for cache in lm.layout.block_caches:
        kv_cache = cache.name.startswith(("key_cache.", "value_cache."))
        assert cache.element_type == (element if kv_cache else ov.Type.f32), cache.name  # QSA caches stay f32
    assert all(t.element_type == ov.Type.f32 for t in lm.layout.tables)
    assert lm.layout.la_row_bytes == LA_ROW_BYTES.get(model, 0)
    for cache in lm.layout.block_caches:
        assert _bound(lm, cache.name).get_byte_size() == lm.num_blocks * cache.row_bytes


@pytest.mark.parametrize("kv", ["f16", "u8", "u4"])
def test_kv_precision_reservation_size_does_not_change_the_result(model, kv):
    """Quantized blocks (a u4 block whose last axis is not byte aligned included) are addressed like f32 ones."""
    small = _run(_lm(model, kv, max_model_len=PREFILL + DECODE), model, chunk=16)
    np.testing.assert_array_equal(small, _reference(model, kv, chunk=16))
    assert np.isfinite(small).all()


@pytest.mark.parametrize("kv", ["f16", "u8", "u4"])
def test_a_quantized_cache_is_smaller(model, kv):
    """The reservation for the same length shrinks with the precision (QSA index caches stay f32)."""
    f32 = _lm(model, max_model_len=PREFILL).cache.allocated_bytes
    assert _lm(model, kv, max_model_len=PREFILL).cache.allocated_bytes < f32


def test_f16_cache_stays_close_to_f32(model):
    np.testing.assert_allclose(_reference(model, "f16"), _reference(model), rtol=2e-2, atol=2e-2)


# ------------------------------------------------------------------------------------------ inputs
def test_forward_needs_a_token(model):
    lm = _lm(model)
    prompt = _embedded(model)
    step = prompt.step(0, 1)
    with pytest.raises(ValueError, match="at least one token"):
        lm.forward(PagedStep(step.inputs_embeds[:0], step.position_ids[..., :0], {}), past_len=0)


def test_forward_names_missing_extra_inputs(model):
    if not EXTRA_INPUTS[model]:
        pytest.skip("no model-specific inputs")
    lm = _lm(model)
    step = _embedded(model).step(0, 4)
    with pytest.raises(ValueError, match=re.escape(sorted(EXTRA_INPUTS[model])[0])):
        lm.forward(PagedStep(step.inputs_embeds, step.position_ids, {}), past_len=0)


def test_release_drops_the_caches(model):
    lm = _lm(model)
    lm.release()
    assert lm.num_blocks == 0 and not lm.cache.caches and not lm.cache.tables
    assert lm.request is None and lm.compiled is None


# ------------------------------------------------------------------------------------------ pipeline
def _greedy(pipe: VLMPipeline, max_new_tokens: int):
    return pipe.generation_config(max_new_tokens=max_new_tokens, do_sample=False, ignore_eos=True)


def test_the_default_max_model_len_is_the_models(model):
    pipe = VLMPipeline(_ov_dir(model), "CPU", F32, core=_core())
    try:
        assert pipe.max_model_len == pipe.model_max_len == _model_max_len(model)
        assert pipe.language_model.num_blocks == math.ceil(_model_max_len(model) / CPU_BLOCK_SIZE)
    finally:
        pipe.release()


def test_max_model_len_past_the_models_is_refused(model, monkeypatch):
    monkeypatch.delenv("OPENARC_ALLOW_LONG_MAX_MODEL_LEN", raising=False)
    with pytest.raises(ValueError, match="greater than the model's maximum length"):
        VLMPipeline(_ov_dir(model), "CPU", F32, max_model_len=_model_max_len(model) + 1, core=_core())


def test_unset_max_tokens_generates_to_max_model_len(model):
    """vLLM: without max_new_tokens a request may use everything the prompt leaves."""
    prompt = len(_prepared(model, "text").input_ids)
    pipe = VLMPipeline(_ov_dir(model), "CPU", F32, max_model_len=prompt + 3, core=_core())
    try:
        config = _greedy(pipe, None)
        assert config.max_new_tokens is None
        result = pipe.generate(_prepared(model, "text"), config)
        assert len(result.token_ids) == 3 and result.finish_reason == "length"
        capped = pipe.generate(_prepared(model, "text"), _greedy(pipe, 50))
        assert capped.token_ids == result.token_ids
    finally:
        pipe.release()


def test_a_prompt_past_max_model_len_is_refused(model):
    prepared = _prepared(model, "text")
    pipe = VLMPipeline(_ov_dir(model), "CPU", F32, max_model_len=len(prepared.input_ids), core=_core())
    try:
        with pytest.raises(ContextLengthError, match=rf"Input length \({len(prepared.input_ids)}\) exceeds"):
            pipe.generation_limit(prepared, _greedy(pipe, 1))
        with pytest.raises(ContextLengthError):
            pipe.generate(prepared, _greedy(pipe, 1))
    finally:
        pipe.release()


def test_requests_reuse_the_reservation(model):
    pipe = _pipe(model)
    pointers = _pointers(pipe.language_model)
    first = pipe.generate(_prepared(model, "text"), _greedy(pipe, 4)).token_ids
    stopped = pipe.generate(_prepared(model, "text"), _greedy(pipe, 8), on_token=lambda token: True)
    assert stopped.finish_reason == "stop" and stopped.token_ids == first[:1]
    assert pipe.generate(_prepared(model, "text"), _greedy(pipe, 4)).token_ids == first
    assert _pointers(pipe.language_model) == pointers
