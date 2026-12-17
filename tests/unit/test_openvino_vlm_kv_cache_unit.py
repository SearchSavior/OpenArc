"""Cache layout, ``max_model_len`` and the load-time reservation (``kv_cache``), without compiling a model.

Ports are real OpenVINO parameter outputs shaped like the compiled cache inputs of the CPU / GPU plugins; the infer
request is a recorder. Inference over the tiny IRs is in ``tests/tiny_vlm/test_paged_runtime.py``; the derived
length of every released checkpoint is held in ``test_openvino_vlm_hub_max_model_len_unit.py``.
"""

from __future__ import annotations

import openvino as ov
import pytest
from openvino import opset13 as ops

from src.engine.openvino.vlm import kv_cache
from src.engine.openvino.vlm.errors import ContextLengthError
from src.engine.openvino.vlm.kv_cache import (
    AUTO,
    GIB,
    CacheLayout,
    CacheMemoryError,
    DeviceMemory,
    PagedCache,
    canonical_name,
    derive_max_model_len,
    device_memory,
    element_bytes,
    generation_limit,
    gpu_memory,
    parse_max_model_len,
    plan_reservation,
    resolve_max_model_len,
)


def _port(name, shape, element=ov.Type.f32, extra_names=()):
    param = ops.parameter(ov.PartialShape(shape), element, name=name)
    param.output(0).get_tensor().set_names({name, *extra_names})
    return param.output(0)


def _kv_ports(layers=2, heads=2, block=32, dim=8, element=ov.Type.f32):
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


# ------------------------------------------------------------------------------------------ max_model_len
@pytest.mark.parametrize(
    "value, expected",
    [
        (None, None),
        (4096, 4096),
        ("4096", 4096),
        (" 4096 ", 4096),
        ("32k", 32_000),
        ("1.5k", 1_500),
        ("32K", 32_768),
        ("1M", 1_048_576),
        ("1m", 1_000_000),
        ("auto", AUTO),
        ("AUTO", AUTO),
        (-1, AUTO),
        ("-1", AUTO),
    ],
)
def test_parse_max_model_len(value, expected):
    assert parse_max_model_len(value) == expected


@pytest.mark.parametrize("value", [0, -2, "0", "lots", "1.5K", "", True, "k"])
def test_parse_max_model_len_rejects(value):
    with pytest.raises(ValueError):
        parse_max_model_len(value)


@pytest.mark.parametrize(
    "config, expected",
    [
        ({"max_position_embeddings": 4096}, 4096),
        ({"text_config": {"max_position_embeddings": 262144}, "vision_config": {"max_position_embeddings": 64}}, 262144),
        ({"llm_config": {"max_position_embeddings": 32768}}, 32768),
        ({"max_position_embeddings": 8192, "seq_length": 4096}, 4096),  # the smallest key wins
        ({"max_position_embeddings": 4096, "rope_scaling": {"type": "linear", "factor": 4.0}}, 16384),
        ({"max_position_embeddings": 4096, "rope_scaling": {"rope_type": "dynamic", "factor": 2}}, 8192),
        ({"max_position_embeddings": 131072, "rope_scaling": {"rope_type": "llama3", "factor": 8.0}}, 131072),
        ({"max_position_embeddings": 32768, "rope_scaling": {"rope_type": "yarn", "factor": 4.0}}, 32768),
        ({"max_position_embeddings": 4096, "rope_parameters": {"rope_type": "default", "rope_theta": 1e6}}, 4096),
        ({"max_position_embeddings": 131072, "rope_parameters": {"full_attention": {"rope_type": "proportional"}}}, 131072),
        ({"hidden_size": 8}, 2048),
        ({"max_position_embeddings": None, "n_positions": 1024}, 1024),
    ],
)
def test_derive_max_model_len(config, expected):
    assert derive_max_model_len(config) == expected


def test_resolve_max_model_len(monkeypatch):
    monkeypatch.delenv("OPENARC_ALLOW_LONG_MAX_MODEL_LEN", raising=False)
    assert resolve_max_model_len(None, 8192) == (8192, False)
    assert resolve_max_model_len("4k", 8192) == (4000, False)
    assert resolve_max_model_len("auto", 8192) == (8192, True)
    assert resolve_max_model_len(8192, 8192) == (8192, False)
    with pytest.raises(ValueError, match="greater than the model's maximum length"):
        resolve_max_model_len(8193, 8192)
    monkeypatch.setenv("OPENARC_ALLOW_LONG_MAX_MODEL_LEN", "1")
    assert resolve_max_model_len(16384, 8192) == (16384, False)


@pytest.mark.parametrize(
    "prompt, asked, expected",
    [(10, None, 90), (10, 5, 5), (10, 500, 90), (10, 0, 0), (99, None, 1), (99, 7, 1)],
)
def test_generation_limit(prompt, asked, expected):
    """Prompt + generated tokens never pass max_model_len; an unset max_tokens takes all that is left."""
    assert generation_limit(prompt, asked, 100) == expected


@pytest.mark.parametrize("prompt", [100, 101])
def test_a_prompt_that_leaves_no_room_is_refused(prompt):
    with pytest.raises(ContextLengthError, match=rf"Input length \({prompt}\) exceeds model's maximum context length \(100\)"):
        generation_limit(prompt, None, 100)
    assert issubclass(ContextLengthError, ValueError)  # a client error: 400, the model stays loaded


# ------------------------------------------------------------------------------------------ layout
@pytest.mark.parametrize(
    "element, count, expected",
    [(ov.Type.f32, 3, 12), (ov.Type.f16, 3, 6), (ov.Type.bf16, 5, 10), (ov.Type.u8, 7, 7), (ov.Type.i8, 7, 7), (ov.Type.u4, 4, 2), (ov.Type.u4, 3, 2), (ov.Type.u4, 1, 1)],
)
def test_element_bytes_pack_sub_byte_types(element, count, expected):
    assert element_bytes(element, count) == expected


def test_canonical_name_skips_generated_names():
    assert canonical_name(_port("position_ids", [-1], extra_names=("309", "query_positions"))) == "position_ids"
    assert canonical_name(_port("17", [-1])) == "17"


def test_layout_collects_blocks_and_tables():
    layout = CacheLayout.from_ports(_hybrid_ports())
    assert [c.name for c in layout.block_caches] == ["key_cache.0", "value_cache.0"]
    assert [t.name for t in layout.tables] == ["conv_state_table.0", "gated_delta_state_table.0"]
    assert layout.block_size == 32
    assert layout.kv_block_bytes == 2 * 2 * 32 * 8 * 4
    assert layout.la_row_bytes == (16 * 3 + 2 * 4 * 4) * 4
    assert [layout.blocks_for(t) for t in (1, 32, 33, 64, 65)] == [1, 1, 2, 2, 3]
    assert layout.bytes_for(33) == 2 * layout.kv_block_bytes + layout.la_row_bytes


@pytest.mark.parametrize("block", [16, 32, 256])
def test_block_size_is_the_plugins(block):
    """Whatever the plugin chose (16 on GPU, 32 on CPU, 256 with GPU XAttention) is read off the value cache."""
    assert CacheLayout.from_ports(_kv_ports(block=block)).block_size == block


def test_key_cache_layout_does_not_set_the_block_size():
    """A quantized CPU key cache packs scales into its token axis ([heads, 32 + 8, dim]); the GPU plugin can
    transpose it ([heads, dim, 16]). Only value / index-key caches carry the block size."""
    cpu_u8 = [_port("key_cache.0", [-1, 2, 40, 8], ov.Type.u8), _port("value_cache.0", [-1, 2, 32, 16], ov.Type.u8)]
    assert CacheLayout.from_ports(cpu_u8).block_size == 32
    gpu = [_port("key_cache.0", [-1, 2, 8, 16]), _port("value_cache.0", [-1, 2, 16, 8])]
    assert CacheLayout.from_ports(gpu).block_size == 16


def test_quantized_layout_counts_packed_bytes():
    ports = [_port("key_cache.0", [-1, 2, 40, 8], ov.Type.u8), _port("value_cache.0", [-1, 2, 32, 16], ov.Type.u8)]
    assert CacheLayout.from_ports(ports).kv_block_bytes == 2 * 40 * 8 + 2 * 32 * 16
    ports = [_port("key_cache.0", [-1, 1, 48, 3], ov.Type.u4), _port("value_cache.0", [-1, 1, 32, 19], ov.Type.u4)]
    assert CacheLayout.from_ports(ports).kv_block_bytes == (48 * 3 + 1) // 2 + (32 * 19) // 2


def test_qsa_caches_are_paged_blocks():
    ports = _kv_ports(layers=1) + [
        _port("index_key_cache.0", [-1, 1, 32, 16]),
        _port("index_block_rope_cache.0", [-1, 8, 32]),
        _port("block_index_keys_cache.0", [-1, 1, 8, 16]),
    ]
    layout = CacheLayout.from_ports(ports)
    assert len(layout.block_caches) == 5
    assert layout.kv_block_bytes == (2 * 2 * 32 * 8 + 32 * 16 + 8 * 32 + 8 * 16) * 4


def test_layout_rejects_disagreeing_block_sizes():
    ports = _kv_ports(layers=1) + [_port("index_key_cache.0", [-1, 1, 16, 16])]
    with pytest.raises(RuntimeError, match="disagree on tokens per block"):
        CacheLayout.from_ports(ports)


def test_layout_needs_a_value_cache_for_its_blocks():
    with pytest.raises(RuntimeError, match="No value cache"):
        CacheLayout.from_ports([_port("key_cache.0", [-1, 2, 32, 8])])


@pytest.mark.parametrize("shape", [[-1, -1, -1, -1], [-1, 2, -1, 8]])
def test_layout_needs_compiled_shapes(shape):
    """Before compilation the cache inputs are fully dynamic: the layout only exists on the compiled model."""
    with pytest.raises(RuntimeError, match="static past dim 0"):
        CacheLayout.from_ports([_port("value_cache.0", shape)])


def test_layout_needs_a_rank():
    with pytest.raises(RuntimeError, match="static rank"):
        CacheLayout.from_ports([_port("value_cache.0", [-1])])


def test_max_tokens_for_memory():
    layout = CacheLayout.from_ports(_hybrid_ports())
    block, row = layout.kv_block_bytes, layout.la_row_bytes
    assert layout.max_tokens_for(row + 3 * block) == 96
    assert layout.max_tokens_for(row + 3 * block - 1) == 64
    assert layout.max_tokens_for(row + block - 1) == 0
    assert layout.max_tokens_for(row - 1) == 0
    # Each key / value tensor holds 2048 bytes a block: a 2-block cap per tensor binds before total memory.
    assert layout.max_tokens_for(row + 100 * block, max_allocation=2 * 2048 + 1) == 64


def test_tables_only_models_are_not_bounded_by_blocks():
    layout = CacheLayout.from_ports([_port("conv_state_table.0", [-1, 4, 3])])
    assert layout.max_tokens_for(layout.la_row_bytes) > 2**40
    assert layout.max_tokens_for(layout.la_row_bytes - 1) == 0


# ------------------------------------------------------------------------------------------ reservation
def test_a_reservation_that_fits_is_taken_as_asked():
    layout = CacheLayout.from_ports(_hybrid_ports())
    assert plan_reservation(layout, 4096, DeviceMemory(layout.bytes_for(4096))) == 4096


def test_a_reservation_that_does_not_fit_fails_the_load_with_an_estimate():
    layout = CacheLayout.from_ports(_hybrid_ports())
    memory = DeviceMemory(layout.bytes_for(4096) - 1)
    with pytest.raises(CacheMemoryError, match="estimated maximum model length is 4064") as error:
        plan_reservation(layout, 4096, memory)
    assert "max_model_len=4096" in str(error.value) and "Decrease max_model_len" in str(error.value)


def test_no_estimate_when_nothing_fits():
    layout = CacheLayout.from_ports(_hybrid_ports())
    with pytest.raises(CacheMemoryError) as error:
        plan_reservation(layout, 64, DeviceMemory(layout.la_row_bytes), fit_to_memory=True)
    assert "estimated maximum" not in str(error.value)


def test_auto_fits_the_reservation_to_memory():
    layout = CacheLayout.from_ports(_hybrid_ports())
    assert plan_reservation(layout, 4096, DeviceMemory(layout.bytes_for(1000)), fit_to_memory=True) == 1024
    assert plan_reservation(layout, 4096, DeviceMemory(10 * GIB), fit_to_memory=True) == 4096  # never past the model's limit


def test_the_allocation_cap_is_named():
    layout = CacheLayout.from_ports(_kv_ports())
    with pytest.raises(CacheMemoryError, match="at most 0.00 GiB per cache tensor"):
        plan_reservation(layout, 4096, DeviceMemory(10 * GIB, max_allocation=4096))


# ------------------------------------------------------------------------------------------ device memory
class _Core:
    def __init__(self, statistics, total, max_alloc):
        self.values = {"GPU_MEMORY_STATISTICS": statistics, "GPU_DEVICE_TOTAL_MEM_SIZE": total, "GPU_DEVICE_MAX_ALLOC_MEM_SIZE": max_alloc}

    def get_property(self, device, name):
        assert device == "GPU.0"
        return self.values[name]


def test_gpu_memory_is_what_the_plugin_has_not_allocated():
    core = _Core({"cl_mem": 100, "usm_device": 900, "usm_host": 1000}, 16000, 4000)
    assert gpu_memory(core, "GPU.0") == DeviceMemory(16000 - 2000, 4000)
    assert gpu_memory(_Core({"usm_device": 20000}, 16000, 1), "GPU.0").free_bytes == 0


def test_cpu_memory_is_mem_available(tmp_path, monkeypatch):
    meminfo = tmp_path / "meminfo"
    meminfo.write_text("MemTotal:       16384 kB\nMemFree:         1024 kB\nMemAvailable:    8192 kB\n")
    assert kv_cache._meminfo("MemAvailable", str(meminfo)) == 8192 * 1024
    assert kv_cache._meminfo("MemAvailable", str(tmp_path / "missing")) is None
    monkeypatch.setattr(kv_cache, "_meminfo", lambda field, path="": 12345 if field == "MemAvailable" else None)
    assert kv_cache.cpu_memory(None, "CPU") == DeviceMemory(12345)


def test_device_memory_picks_the_probe_by_family(monkeypatch):
    seen = []
    monkeypatch.setitem(kv_cache.MEMORY_PROBES, "GPU", lambda core, device: seen.append(device) or DeviceMemory(1))
    assert device_memory(None, "GPU.1") == DeviceMemory(1) and seen == ["GPU.1"]
    with pytest.raises(RuntimeError, match="No memory probe for device NPU"):
        device_memory(None, "NPU")


# ------------------------------------------------------------------------------------------ allocation
def _cache(ports=None, tokens=100):
    layout = CacheLayout.from_ports(ports or _hybrid_ports())
    request = _Request()
    return PagedCache(layout, request, tokens), request


def test_every_cache_tensor_is_allocated_and_bound_once():
    cache, request = _cache(tokens=100)
    assert cache.num_blocks == 4 and cache.capacity_tokens == 128
    assert set(request.bound) == {"key_cache.0", "value_cache.0", "conv_state_table.0", "gated_delta_state_table.0"}
    assert list(request.bound["key_cache.0"].get_shape()) == [4, 2, 32, 8]
    assert list(request.bound["conv_state_table.0"].get_shape()) == [1, 16, 3]
    assert request.bound["key_cache.0"] is cache.caches["key_cache.0"]
    assert cache.allocated_bytes == cache.layout.bytes_for(100)


@pytest.mark.parametrize("element", [ov.Type.u8, ov.Type.u4, ov.Type.f16])
def test_packed_caches_are_sized_in_bytes(element):
    ports = [_port("key_cache.0", [-1, 1, 40, 3], element), _port("value_cache.0", [-1, 1, 32, 3], element)]
    cache, request = _cache(ports, tokens=64)
    for name, tensor in request.bound.items():
        row = next(c for c in cache.layout.block_caches if c.name == name).row_bytes
        assert tensor.get_byte_size() == 2 * row


def test_zero_tables():
    cache, request = _cache()
    for tensor in cache.tables.values():
        tensor.data[...] = 7.0
    cache.zero_tables()
    for name in ("conv_state_table.0", "gated_delta_state_table.0"):
        assert not request.bound[name].data.any()


def test_release():
    cache, _ = _cache()
    cache.release()
    assert cache.num_blocks == 0 and not cache.caches and not cache.tables
