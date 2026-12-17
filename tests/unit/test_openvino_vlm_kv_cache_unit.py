"""Cache layout, reservation arithmetic and allocation rules (``kv_cache``), without compiling a model.

Ports are real OpenVINO parameter outputs with the shapes the CPU / GPU plugins give compiled cache inputs; the
infer request is a recorder. Inference over the tiny IRs is in ``tests/tiny_vlm/test_paged_runtime.py``.
"""

from __future__ import annotations

import numpy as np
import openvino as ov
import pytest
from openvino import opset13 as ops

from src.engine.openvino.vlm import kv_cache
from src.engine.openvino.vlm.kv_cache import (
    CPU_BLOCK_SIZE,
    GIB,
    GPU_BLOCK_SIZE,
    GPU_XATTENTION_BLOCK_SIZE,
    GROWTH_TOKENS,
    CacheBudget,
    CacheBudgetError,
    CacheCapacityError,
    CacheLayout,
    PagedCache,
    block_size_for,
    canonical_name,
    element_bytes,
    gpu_available_memory,
    plan_kv_blocks,
    reservation_tokens,
)


def _port(name, shape, element=ov.Type.f32, extra_names=()):
    param = ops.parameter(ov.PartialShape(shape), element, name=name)
    param.output(0).get_tensor().set_names({name, *extra_names})
    return param.output(0)


def _kv_ports(layers=2, heads=2, block=CPU_BLOCK_SIZE, dim=8, element=ov.Type.f32):
    ports = []
    for i in range(layers):
        ports.append(_port(f"key_cache.{i}", [-1, heads, block, dim], element))
        ports.append(_port(f"value_cache.{i}", [-1, heads, block, dim], element))
    return ports


def _hybrid_ports():
    return _kv_ports(layers=1) + [
        _port("conv_state_table.0", [-1, 16, 3]),
        _port("gated_delta_state_table.0", [-1, 2, 4, 4]),
        _port("inputs_embeds", [-1, 16]),
        _port("la.block_indices", [-1], ov.Type.i32),
    ]


class _Request:
    def __init__(self):
        self.bound = {}

    def set_tensor(self, port, tensor):
        self.bound[port.get_any_name()] = tensor


# ------------------------------------------------------------------------------------------ sizes
@pytest.mark.parametrize(
    "element, count, expected",
    [(ov.Type.f32, 3, 12), (ov.Type.f16, 3, 6), (ov.Type.bf16, 5, 10), (ov.Type.u8, 7, 7), (ov.Type.i8, 7, 7), (ov.Type.u4, 4, 2), (ov.Type.u4, 3, 2), (ov.Type.u4, 1, 1)],
)
def test_element_bytes_pack_sub_byte_types(element, count, expected):
    assert element_bytes(element, count) == expected


@pytest.mark.parametrize(
    "is_gpu, value_dim, expected",
    [(False, None, CPU_BLOCK_SIZE), (False, 256, CPU_BLOCK_SIZE), (True, 16, GPU_BLOCK_SIZE), (True, None, GPU_BLOCK_SIZE), (True, 256, GPU_XATTENTION_BLOCK_SIZE)],
)
def test_block_size_follows_the_device(is_gpu, value_dim, expected):
    assert block_size_for(is_gpu, value_dim) == expected


def test_canonical_name_skips_generated_names():
    port = _port("position_ids", [-1], extra_names=("309", "query_positions"))
    assert canonical_name(port) == "position_ids"
    assert canonical_name(_port("17", [-1])) == "17"


# ------------------------------------------------------------------------------------------ layout
def test_layout_collects_blocks_and_tables():
    layout = CacheLayout.from_ports(_hybrid_ports(), is_gpu=False)
    assert [c.name for c in layout.block_caches] == ["key_cache.0", "value_cache.0"]
    assert [t.name for t in layout.tables] == ["conv_state_table.0", "gated_delta_state_table.0"]
    assert layout.block_size == CPU_BLOCK_SIZE
    assert layout.kv_block_bytes == 2 * 2 * 32 * 8 * 4
    assert layout.la_row_bytes == (16 * 3 + 2 * 4 * 4) * 4
    assert layout.num_cache_tensors == 4
    assert layout.bytes_for(3) == 3 * layout.kv_block_bytes + layout.la_row_bytes
    assert layout.bytes_for(3, la_rows=2) == 3 * layout.kv_block_bytes + 2 * layout.la_row_bytes
    assert [layout.blocks_for(t) for t in (1, 32, 33, 64, 65)] == [1, 1, 2, 2, 3]


def test_layout_without_tables_charges_no_row():
    layout = CacheLayout.from_ports(_kv_ports(), is_gpu=False)
    assert layout.la_row_bytes == 0 and layout.bytes_for(2, la_rows=5) == 2 * layout.kv_block_bytes


def test_quantized_cpu_layout_counts_packed_scales():
    """A u8 key block is [heads, 32 + 8, dim] (per-channel scale / zero point), a value block [heads, 32, dim + 8];
    u4 packs two to a byte and needs 16 more elements on the same axes."""
    ports = [_port("key_cache.0", [-1, 2, 40, 8], ov.Type.u8), _port("value_cache.0", [-1, 2, 32, 16], ov.Type.u8)]
    assert CacheLayout.from_ports(ports, is_gpu=False).kv_block_bytes == 2 * 40 * 8 + 2 * 32 * 16
    ports = [_port("key_cache.0", [-1, 1, 48, 3], ov.Type.u4), _port("value_cache.0", [-1, 1, 32, 19], ov.Type.u4)]
    assert CacheLayout.from_ports(ports, is_gpu=False).kv_block_bytes == (48 * 3 + 1) // 2 + (32 * 19) // 2


def test_qsa_caches_are_paged_blocks():
    ports = _kv_ports(layers=1) + [
        _port("index_key_cache.0", [-1, 1, 32, 16]),
        _port("index_block_rope_cache.0", [-1, 8, 32]),
        _port("block_index_keys_cache.0", [-1, 1, 8, 16]),
    ]
    layout = CacheLayout.from_ports(ports, is_gpu=False)
    assert len(layout.block_caches) == 5
    assert layout.kv_block_bytes == (2 * 2 * 32 * 8 + 32 * 16 + 8 * 32 + 8 * 16) * 4


def test_gpu_layout_reads_the_block_size_off_the_value_cache():
    assert CacheLayout.from_ports(_kv_ports(block=16), is_gpu=True).block_size == GPU_BLOCK_SIZE
    assert CacheLayout.from_ports(_kv_ports(block=256), is_gpu=True).block_size == GPU_XATTENTION_BLOCK_SIZE


def test_gpu_key_cache_layout_is_not_checked():
    """The GPU plugin can transpose its key cache ([blocks, heads, dim, 16]); only value / index-key caches are
    held to the block size, as GenAI does."""
    ports = [_port("key_cache.0", [-1, 2, 8, 16]), _port("value_cache.0", [-1, 2, 16, 8])]
    assert CacheLayout.from_ports(ports, is_gpu=True).block_size == GPU_BLOCK_SIZE


@pytest.mark.parametrize("name", ["value_cache.0", "index_key_cache.0"])
def test_layout_rejects_the_wrong_block_size(name):
    ports = [_port("key_cache.0", [-1, 2, 32, 8]), _port(name, [-1, 2, 16, 8])]
    if name != "value_cache.0":
        ports.append(_port("value_cache.0", [-1, 2, 32, 8]))
    with pytest.raises(RuntimeError, match=f"{name} holds 16 tokens per block, expected 32"):
        CacheLayout.from_ports(ports, is_gpu=False)


@pytest.mark.parametrize("shape", [[-1, -1, -1, -1], [-1, 2, -1, 8]])
def test_layout_needs_compiled_shapes(shape):
    """Before compilation the cache inputs are fully dynamic: the layout only exists on the compiled model."""
    with pytest.raises(RuntimeError, match="static past dim 0"):
        CacheLayout.from_ports([_port("key_cache.0", shape)], is_gpu=False)


def test_layout_needs_a_rank():
    with pytest.raises(RuntimeError, match="static rank"):
        CacheLayout.from_ports([_port("key_cache.0", [-1])], is_gpu=False)


# ------------------------------------------------------------------------------------------ budget
def test_budget_rejects_negatives():
    with pytest.raises(CacheBudgetError):
        CacheBudget(cache_size=-1)
    with pytest.raises(CacheBudgetError):
        CacheBudget(num_kv_blocks=-1)
    assert not CacheBudget().fixed and CacheBudget(cache_size=1).fixed and CacheBudget(num_kv_blocks=1).fixed


def test_dynamic_budget_plans_nothing():
    layout = CacheLayout.from_ports(_kv_ports(), is_gpu=False)
    assert plan_kv_blocks(layout, CacheBudget(), available_bytes=0) is None


def test_num_kv_blocks_is_taken_as_given():
    layout = CacheLayout.from_ports(_hybrid_ports(), is_gpu=False)
    needed = layout.bytes_for(7)
    assert plan_kv_blocks(layout, CacheBudget(num_kv_blocks=7), needed) == 7
    assert plan_kv_blocks(layout, CacheBudget(cache_size=100, num_kv_blocks=7), needed) == 7
    with pytest.raises(CacheBudgetError, match="needs"):
        plan_kv_blocks(layout, CacheBudget(num_kv_blocks=7), needed - 1)


def test_cache_size_takes_the_linear_attention_row_out_first():
    layout = CacheLayout.from_ports(_hybrid_ports(), is_gpu=False)
    blocks = plan_kv_blocks(layout, CacheBudget(cache_size=2), 2 * GIB)
    assert blocks == (2 * GIB - layout.la_row_bytes) // layout.kv_block_bytes
    assert blocks < 2 * GIB // layout.kv_block_bytes  # this layout's row costs a block
    assert plan_kv_blocks(layout, CacheBudget(cache_size=2), 2 * GIB, la_rows=3) == (2 * GIB - 3 * layout.la_row_bytes) // layout.kv_block_bytes


def test_cache_size_must_fit_in_available_memory():
    layout = CacheLayout.from_ports(_kv_ports(), is_gpu=False)
    with pytest.raises(CacheBudgetError, match="more than"):
        plan_kv_blocks(layout, CacheBudget(cache_size=1), GIB - 1)


def test_cache_size_too_small_for_a_block():
    huge = [_port("key_cache.0", [-1, 1024, 32, 8192]), _port("value_cache.0", [-1, 1024, 32, 8192])]
    layout = CacheLayout.from_ports(huge, is_gpu=False)
    assert layout.kv_block_bytes > GIB
    with pytest.raises(CacheBudgetError, match="holds no"):
        plan_kv_blocks(layout, CacheBudget(cache_size=1), 4 * GIB)


def test_cache_size_too_small_for_the_linear_attention_row():
    ports = _kv_ports(layers=1) + [_port("conv_state_table.0", [-1, 1024, 1024, 300])]
    layout = CacheLayout.from_ports(ports, is_gpu=False)
    with pytest.raises(CacheBudgetError, match="linear-attention state"):
        plan_kv_blocks(layout, CacheBudget(cache_size=1), 4 * GIB)


def test_tables_only_models_reserve_no_blocks():
    layout = CacheLayout.from_ports([_port("conv_state_table.0", [-1, 4, 3])], is_gpu=False)
    assert plan_kv_blocks(layout, CacheBudget(cache_size=1), GIB) == 0


@pytest.mark.parametrize(
    "prompt, max_new, expected",
    [(100, 50, 150), (100, 500, 200), (100, None, 200), (100, 0, 100), (0, 10, 1), (1, 1, 2), (7, 3, 10)],
)
def test_reservation_tokens(prompt, max_new, expected):
    """GenAI: ``min(2 * prompt, prompt + max_new_tokens)``, never below the prompt (nor zero)."""
    assert reservation_tokens(prompt, max_new) == expected


# ------------------------------------------------------------------------------------------ device memory
class _Core:
    def __init__(self, statistics, device_type, total, max_alloc):
        self.values = {"GPU_MEMORY_STATISTICS": statistics, "DEVICE_TYPE": device_type, "GPU_DEVICE_TOTAL_MEM_SIZE": total, "GPU_DEVICE_MAX_ALLOC_MEM_SIZE": max_alloc}

    def get_property(self, device, name):
        assert device == "GPU.0"
        return self.values[name]


def test_discrete_gpu_memory_ignores_host_allocations():
    core = _Core({"cl_mem": 100, "usm_device": 900, "usm_host": 5000}, "Type.DISCRETE", 16000, 10**9)
    assert gpu_available_memory(core, "GPU.0", 4) == 16000 - 1100


def test_integrated_gpu_memory_counts_host_allocations():
    core = _Core({"cl_mem": 100, "usm_device": 900, "usm_host": 1000}, "Type.INTEGRATED", 16000, 10**9)
    assert gpu_available_memory(core, "GPU.0", 4) == 16000 - 2200


def test_gpu_memory_is_capped_per_cache_tensor():
    core = _Core({}, "Type.DISCRETE", 16000, 1000)
    assert gpu_available_memory(core, "GPU.0", 3) == 3000
    assert gpu_available_memory(core, "GPU.0", 0) == 1000
    assert gpu_available_memory(_Core({"usm_device": 20000}, "Type.DISCRETE", 16000, 10**9), "GPU.0", 1) == 0


def test_cpu_memory_is_mem_total(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16384 kB\nMemFree:        1024 kB\n")
    assert kv_cache._meminfo_total(str(meminfo)) == 16384 * 1024
    assert kv_cache._meminfo_total(str(tmp_path / "missing")) is None
    monkeypatch.setattr(kv_cache, "_meminfo_total", lambda path="": 12345)
    assert kv_cache.cpu_available_memory() == 12345


# ------------------------------------------------------------------------------------------ allocation
def _cache(ports=None, **kwargs):
    layout = CacheLayout.from_ports(ports or _hybrid_ports(), is_gpu=False)
    request = _Request()
    return PagedCache(layout, request, **kwargs), request


def test_tables_are_bound_at_construction():
    cache, request = _cache()
    assert cache.num_blocks == 0 and not cache.caches
    assert set(request.bound) == {"conv_state_table.0", "gated_delta_state_table.0"}
    assert list(request.bound["conv_state_table.0"].get_shape()) == [1, 16, 3]
    assert cache.allocated_bytes == cache.layout.la_row_bytes


def test_fixed_blocks_are_bound_at_construction():
    cache, request = _cache(fixed_blocks=4)
    assert cache.fixed and cache.num_blocks == 4 and cache.capacity_tokens == 128
    assert list(request.bound["key_cache.0"].get_shape()) == [4, 2, 32, 8]
    assert cache.allocated_bytes == cache.layout.bytes_for(4)


def test_fixed_cache_rejects_more_tokens():
    cache, request = _cache(fixed_blocks=2)
    tensor = request.bound["key_cache.0"]
    cache.grow_for(64)
    cache.reserve(10)
    assert request.bound["key_cache.0"] is tensor
    with pytest.raises(CacheCapacityError, match="needs 65 cached tokens"):
        cache.grow_for(65)
    with pytest.raises(CacheCapacityError):
        cache.reserve(65)
    cache.clear()
    assert cache.num_blocks == 2 and request.bound["key_cache.0"] is tensor


def test_reserve_takes_exactly_what_is_asked():
    cache, _ = _cache()
    cache.reserve(33)
    assert cache.num_blocks == 2
    cache.reserve(64)
    assert cache.num_blocks == 2
    cache.reserve(65)
    assert cache.num_blocks == 3  # a reservation does not add the growth step


def test_growth_adds_the_step():
    step = GROWTH_TOKENS // CPU_BLOCK_SIZE
    cache, _ = _cache()
    cache.grow_for(10)
    assert cache.num_blocks == 1  # the first allocation is what is needed
    cache.grow_for(33)
    assert cache.num_blocks == 1 + step
    cache.grow_for((1 + step) * CPU_BLOCK_SIZE + 10 * GROWTH_TOKENS)
    assert cache.num_blocks == 1 + step + 10 * step  # more than the step when the jump needs it


def test_growth_copies_the_old_blocks():
    cache, request = _cache()
    cache.reserve(64)
    for name, tensor in cache.caches.items():
        tensor.data[...] = np.arange(tensor.get_size(), dtype=np.float32).reshape(tensor.get_shape())
    before = {n: t.data.copy() for n, t in cache.caches.items()}
    cache.grow_for(65)
    for name, old in before.items():
        new = request.bound[name].data
        assert new.shape[0] == cache.num_blocks
        np.testing.assert_array_equal(new[:2], old)


@pytest.mark.parametrize("element", [ov.Type.u8, ov.Type.u4, ov.Type.f16])
def test_growth_copies_packed_blocks_byte_for_byte(element):
    """[blocks, 1, 8, 3] u4 rows are 12 bytes; an ROI copy cannot address them, the raw byte prefix can."""
    ports = [_port("key_cache.0", [-1, 1, 40, 3], element), _port("value_cache.0", [-1, 1, 32, 3], element)]
    cache, request = _cache(ports)
    cache.reserve(64)
    rng = np.random.default_rng(0)
    before = {}
    for name, tensor in cache.caches.items():
        raw = np.asarray(tensor.data).reshape(-1).view(np.uint8)
        raw[...] = rng.integers(0, 256, raw.shape, dtype=np.uint8)
        before[name] = raw.copy()
    cache.grow_for(65)
    for name, old in before.items():
        raw = np.asarray(request.bound[name].data).reshape(-1).view(np.uint8)
        assert raw.size == cache.num_blocks * cache.layout.block_caches[0 if name.startswith("key") else 1].row_bytes
        np.testing.assert_array_equal(raw[: old.size], old)


def test_growth_is_capped_by_spare_memory():
    layout = CacheLayout.from_ports(_kv_ports(), is_gpu=False)
    spare = {"bytes": 3 * layout.kv_block_bytes}
    cache = PagedCache(layout, _Request(), available_memory=lambda: spare["bytes"])
    cache.grow_for(10)
    assert cache.num_blocks == 1
    cache.grow_for(33)
    assert cache.num_blocks == 4  # wanted 1 + 8; memory allows 1 + 3
    spare["bytes"] = 0
    with pytest.raises(CacheCapacityError, match="device memory allows 4"):
        cache.grow_for(4 * CPU_BLOCK_SIZE + 1)
    assert cache.num_blocks == 4


def test_clear_rebinds_empty_tensors():
    cache, request = _cache()
    cache.reserve(100)
    cache.clear()
    assert cache.num_blocks == 0 and cache.capacity_tokens == 0
    for cache_input in cache.layout.block_caches:
        assert request.bound[cache_input.name].get_shape()[0] == 0
    assert cache.allocated_bytes == cache.layout.la_row_bytes
    cache.grow_for(40)  # a fresh allocation, nothing to copy from the empty tensors
    assert cache.num_blocks == 2


def test_zero_tables():
    cache, request = _cache()
    for tensor in cache.tables.values():
        tensor.data[...] = 7.0
    cache.zero_tables()
    for name in ("conv_state_table.0", "gated_delta_state_table.0"):
        assert not request.bound[name].data.any()


def test_release():
    cache, _ = _cache(fixed_blocks=2)
    cache.release()
    assert cache.num_blocks == 0 and not cache.caches and not cache.tables
