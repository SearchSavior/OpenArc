"""The paged runtime on an Intel GPU, over the tiny IRs: the plugin's cache layout, device memory, remote cache
tensors and the load-time reservation. Marked ``gpu``; skipped where OpenVINO lists no GPU::

    pytest tests/tiny_vlm/test_paged_runtime_gpu.py -m gpu

The GPU runs f16 inference (its default), so results are held to the CPU f32 reference loosely, and to themselves
exactly.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import openvino as ov
import pytest

from test_paged_runtime import (  # the CPU suite's fixtures and expectations
    CACHES,
    HYBRID,
    MODELS,
    PREFILL,
    _architecture,
    _core,
    _model_max_len,
    _ov_dir,
    _read,
    _reference,
    _run,
)

from src.engine.openvino.vlm.errors import ContextLengthError
from src.engine.openvino.vlm.kv_cache import CacheMemoryError, DeviceMemory, gpu_memory
from src.engine.openvino.vlm.paged import PagedLanguageModel

pytestmark = pytest.mark.gpu

GPU_BLOCK_SIZES = (16, 256)  # 256 when the plugin picks XAttention


@lru_cache(maxsize=None)
def _gpu() -> str:
    devices = [d for d in _core().available_devices if d.startswith("GPU")]
    if not devices:
        pytest.skip("no GPU device")
    return devices[0]


def _lm(model: str, max_model_len: int = 1024, memory=None, fit: bool = False, **properties) -> PagedLanguageModel:
    return PagedLanguageModel(
        _read(model), _core(), _architecture(model), _gpu(), properties, max_model_len=min(max_model_len, _model_max_len(model)), fit_to_memory=fit, memory=memory
    )


@pytest.fixture(params=MODELS)
def model(request) -> str:
    _gpu()
    _ov_dir(request.param)
    return request.param


def test_the_device_reports_its_memory():
    memory = gpu_memory(_core(), _gpu())
    total = int(_core().get_property(_gpu(), "GPU_DEVICE_TOTAL_MEM_SIZE"))
    assert 0 < memory.free_bytes <= total
    assert 0 < memory.max_allocation <= total


def test_the_gpu_layout(model):
    lm = _lm(model)
    assert lm.is_gpu
    assert lm.block_size in GPU_BLOCK_SIZES
    names = {(c.name.split(".")[0]) for c in lm.layout.block_caches + lm.layout.tables}
    assert names == {prefix for prefix, _ in CACHES[model]}
    for cache in lm.layout.block_caches:
        if cache.name.startswith(("value_cache.", "index_key_cache.")):
            assert cache.row_shape[1] == lm.block_size


def test_the_reservation_is_remote_tensors(model):
    lm = _lm(model, max_model_len=100)
    assert lm.num_blocks == math.ceil(100 / lm.block_size)
    for name, tensor in {**lm.cache.caches, **lm.cache.tables}.items():
        assert isinstance(tensor, ov.RemoteTensor), name
        bound = lm.request.get_tensor(lm._ports[name])
        assert list(bound.get_shape()) == list(tensor.get_shape())
    assert lm.cache.allocated_bytes == lm.layout.bytes_for(100)


def test_compiling_and_reserving_use_device_memory(model):
    before = gpu_memory(_core(), _gpu()).free_bytes
    lm = _lm(model, max_model_len=_model_max_len(model), fit=True)
    after = gpu_memory(_core(), _gpu()).free_bytes
    assert after <= before - lm.cache.allocated_bytes + 64 * 1024**2  # the plugin may pool; never far below it


def test_a_reservation_past_device_memory_fails_with_an_estimate(model):
    probe = gpu_memory(_core(), _gpu())
    with pytest.raises(CacheMemoryError, match="estimated maximum model length"):
        PagedLanguageModel(_read(model), _core(), _architecture(model), _gpu(), {}, max_model_len=2**40)
    assert probe.free_bytes > 0


def test_auto_fits_device_memory(model):
    lm = _lm(model, max_model_len=10**9, memory=lambda: DeviceMemory(10**9 // 4, 10**9 // 8), fit=True)
    assert 0 < lm.max_model_len and lm.cache.allocated_bytes <= 10**9 // 4
    for tensor in lm.cache.caches.values():
        assert tensor.get_byte_size() <= 10**9 // 8


def test_gpu_logits_follow_the_cpu_reference(model):
    gpu = _run(_lm(model), model)
    assert np.isfinite(gpu).all()
    np.testing.assert_allclose(gpu, _reference(model), rtol=5e-2, atol=5e-2)


def test_the_reservation_size_does_not_change_the_result(model):
    np.testing.assert_array_equal(_run(_lm(model, max_model_len=PREFILL + 6), model), _run(_lm(model), model))


def test_a_reused_cache_starts_each_sequence_clean(model):
    """Device tables are zeroed by a host copy before each new sequence."""
    lm = _lm(model)
    fresh = _run(_lm(model), model)
    _run(lm, model, mode="image", prefill=0, decode=2)
    np.testing.assert_array_equal(_run(lm, model), fresh)
    if model in HYBRID:
        assert lm.cache._zeros


def test_past_max_model_len_is_refused(model):
    lm = _lm(model, max_model_len=40)
    with pytest.raises(ContextLengthError):
        _run(lm, model, prefill=40, decode=1)


@pytest.mark.parametrize("kv", ["f16", "u8"])
def test_gpu_kv_precisions(model, kv):
    lm = _lm(model, KV_CACHE_PRECISION=kv)
    result = _run(lm, model)
    assert np.isfinite(result).all()
    np.testing.assert_array_equal(_run(_lm(model, max_model_len=PREFILL + 6, KV_CACHE_PRECISION=kv), model), result)
