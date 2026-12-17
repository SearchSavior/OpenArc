"""Paged cache layout, memory reservation and allocation for one sequence.

Follows OpenVINO GenAI's ``CacheOrchestrator`` / ``KVCacheManager`` / ``LinearAttentionCacheManager`` with one
sequence and no prefix caching:

* Layout (``CacheLayout.from_ports``): ``*cache.N`` inputs (``key_cache``, ``value_cache``, the QSA
  ``index_key_cache`` / ``index_block_rope_cache`` / ``block_index_keys_cache``) are paged by block on dim 0;
  ``*_table.N`` inputs (``conv_state_table``, ``gated_delta_state_table``) hold one row per sequence. One block or
  row costs the bytes of the port's shape without dim 0, at the compiled element type (a quantized CPU cache packs
  its scales into the shape: a u8 key cache is ``[?, heads, 32 + 8, head_dim]``).
* Block size: 32 tokens on CPU, 16 on GPU, 256 when the GPU plugin picked XAttention (read off the value cache's
  dim 2, as GenAI does). ``value_cache`` and ``index_key_cache`` must hold exactly that many tokens per block.
* Reservation (``plan_kv_blocks``, GenAI ``normalize_block_counts``):

  - ``num_kv_blocks`` > 0: that many blocks, reserved at load. They and the linear-attention row must fit in the
    device's available memory.
  - else ``cache_size`` > 0 (GiB): the budget must fit in available memory; the linear-attention row is taken out
    of it and the rest is whole KV blocks, reserved at load.
  - neither: dynamic. Each request reserves ``min(2 * prompt, prompt + max_new_tokens)`` tokens in one allocation,
    the cache grows ``GROWTH_TOKENS`` at a time beyond that (on GPU, only as far as free memory allows), and it is
    freed when the request ends.

  A fixed reservation never grows: a sequence that does not fit fails with ``CacheCapacityError``.
* Growth keeps the cached blocks: dim 0 is outermost, so the old cache is the byte prefix of the new one and is
  copied as raw bytes (an ROI copy cannot address a u4 cache whose last dimension is not byte aligned).

Available memory is GenAI's: ``MemTotal`` on CPU; on GPU, total device memory minus 1.1 x the memory the plugin
reports in use, capped at ``device_max_alloc_mem_size`` per cache tensor.
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openvino as ov

CPU_BLOCK_SIZE = 32
GPU_BLOCK_SIZE = 16
GPU_XATTENTION_BLOCK_SIZE = 256
GIB = 1024**3
#: Tokens the dynamic cache grows by once a request outgrows its reservation (GenAI ``m_cache_growth_num_tokens``).
GROWTH_TOKENS = 256
#: A request reserves this many times its prompt, at most prompt + max_new_tokens (GenAI ``m_kv_blocks_initial_multiplier``).
INITIAL_MULTIPLIER = 2
#: GenAI over-counts the memory the GPU plugin reports in use by this factor (pools, kernels).
GPU_USED_MEMORY_THRESHOLD = 1.1

BLOCK_CACHE_RE = re.compile(r".*cache\.\d+$")
LA_TABLE_RE = re.compile(r".*_table\.\d+$")
#: Block caches whose dim 2 is the token axis of a block.
TOKEN_AXIS_CACHES = ("value_cache.", "index_key_cache.")


class CacheBudgetError(ValueError):
    """The requested reservation cannot be made (larger than the device's memory, or smaller than one block)."""


class CacheCapacityError(RuntimeError):
    """A sequence needs more cached tokens than the fixed reservation holds."""


def element_bytes(element_type: ov.Type, count: int) -> int:
    """Bytes of ``count`` elements, sub-byte types packed (two u4 per byte)."""
    return math.ceil(count * element_type.bitwidth / 8)


@dataclass(frozen=True)
class CacheInput:
    """One cache input: its port, and the shape and bytes of one block (or one row) of it."""

    name: str
    port: ov.Output
    element_type: ov.Type
    row_shape: Tuple[int, ...]

    @property
    def row_bytes(self) -> int:
        return element_bytes(self.element_type, math.prod(self.row_shape))

    def shape(self, rows: int) -> ov.Shape:
        return ov.Shape([rows, *self.row_shape])


def canonical_name(port: ov.Output) -> str:
    """The port's first non-numeric name (the PA transformation can list a generated name first)."""
    names = port.get_names()
    return next((n for n in sorted(names) if not n.isdigit()), port.get_any_name())


def block_size_for(is_gpu: bool, value_block_dim: Optional[int]) -> int:
    """GenAI's per-device block size; XAttention shows as 256-token value-cache blocks on GPU."""
    if not is_gpu:
        return CPU_BLOCK_SIZE
    return GPU_XATTENTION_BLOCK_SIZE if value_block_dim == GPU_XATTENTION_BLOCK_SIZE else GPU_BLOCK_SIZE


def _cache_input(name: str, port: ov.Output) -> CacheInput:
    shape = port.get_partial_shape()
    if shape.rank.is_dynamic or shape.rank.get_length() < 2:
        raise RuntimeError(f"cache input {name} must have a static rank of at least 2, got {shape}")
    dims = []
    for axis in range(1, shape.rank.get_length()):
        if shape[axis].is_dynamic:
            raise RuntimeError(f"cache input {name} must be static past dim 0, got {shape}")
        dims.append(shape[axis].get_length())
    return CacheInput(name, port, port.get_element_type(), tuple(dims))


@dataclass
class CacheLayout:
    """The cache inputs of a compiled paged model and what one block / one sequence row of them costs."""

    block_caches: List[CacheInput]
    tables: List[CacheInput]
    block_size: int

    @classmethod
    def from_ports(cls, ports: Sequence[ov.Output], is_gpu: bool) -> "CacheLayout":
        block_caches, tables = [], []
        for port in ports:
            name = canonical_name(port)
            if BLOCK_CACHE_RE.match(name):
                block_caches.append(_cache_input(name, port))
            elif LA_TABLE_RE.match(name):
                tables.append(_cache_input(name, port))
        value = next((c for c in block_caches if c.name.startswith("value_cache.")), None)
        value_dim = value.row_shape[1] if value is not None and len(value.row_shape) >= 2 else None
        block_size = block_size_for(is_gpu, value_dim)
        for cache in block_caches:
            if cache.name.startswith(TOKEN_AXIS_CACHES):
                tokens = cache.row_shape[1] if len(cache.row_shape) >= 2 else None
                if tokens != block_size:
                    raise RuntimeError(f"{cache.name} holds {tokens} tokens per block, expected {block_size}")
        return cls(block_caches, tables, block_size)

    @property
    def kv_block_bytes(self) -> int:
        """Bytes of one block across every paged cache input (GenAI ``get_block_size_in_bytes``)."""
        return sum(c.row_bytes for c in self.block_caches)

    @property
    def la_row_bytes(self) -> int:
        """Bytes of one sequence's linear-attention state across every table."""
        return sum(t.row_bytes for t in self.tables)

    @property
    def num_cache_tensors(self) -> int:
        return len(self.block_caches) + len(self.tables)

    def blocks_for(self, tokens: int) -> int:
        return math.ceil(tokens / self.block_size)

    def bytes_for(self, num_blocks: int, la_rows: int = 1) -> int:
        return num_blocks * self.kv_block_bytes + (la_rows * self.la_row_bytes if self.tables else 0)


# ------------------------------------------------------------------------------------------------- reservation
@dataclass(frozen=True)
class CacheBudget:
    """The scheduler config's reservation knobs. ``num_kv_blocks`` wins over ``cache_size`` (GiB)."""

    cache_size: int = 0
    num_kv_blocks: int = 0

    def __post_init__(self):
        if self.cache_size < 0 or self.num_kv_blocks < 0:
            raise CacheBudgetError(f"cache_size and num_kv_blocks must be >= 0, got {self}")

    @property
    def fixed(self) -> bool:
        return self.num_kv_blocks > 0 or self.cache_size > 0


def plan_kv_blocks(layout: CacheLayout, budget: CacheBudget, available_bytes: int, la_rows: int = 1) -> Optional[int]:
    """KV blocks to reserve at load, ``None`` for a dynamic cache (GenAI ``normalize_block_counts``, no prefix
    caching: the linear-attention pool is one row per sequence and comes out of the budget first)."""
    la_bytes = la_rows * layout.la_row_bytes if layout.tables else 0
    if budget.num_kv_blocks > 0:
        needed = layout.bytes_for(budget.num_kv_blocks, la_rows)
        if needed > available_bytes:
            raise CacheBudgetError(
                f"num_kv_blocks={budget.num_kv_blocks} needs {needed} bytes; {available_bytes} are available"
            )
        return budget.num_kv_blocks
    if budget.cache_size > 0:
        budget_bytes = budget.cache_size * GIB
        if budget_bytes > available_bytes:
            raise CacheBudgetError(f"cache_size={budget.cache_size} GiB is more than the {available_bytes} bytes available")
        if la_bytes > budget_bytes:
            raise CacheBudgetError(f"the linear-attention state ({la_bytes} bytes) exceeds cache_size={budget.cache_size} GiB")
        if layout.kv_block_bytes == 0:
            return 0
        blocks = (budget_bytes - la_bytes) // layout.kv_block_bytes
        if blocks == 0:
            raise CacheBudgetError(f"cache_size={budget.cache_size} GiB holds no {layout.kv_block_bytes}-byte KV block")
        return blocks
    return None


def reservation_tokens(prompt_tokens: int, max_new_tokens: Optional[int]) -> int:
    """Tokens a dynamic cache reserves when a request arrives (GenAI ``_build_sequence_token_targets``)."""
    target = prompt_tokens * INITIAL_MULTIPLIER
    if max_new_tokens is not None:
        target = min(target, prompt_tokens + max_new_tokens)
    return max(target, prompt_tokens, 1)


# ------------------------------------------------------------------------------------------------- device memory
def _meminfo_total(path: str = "/proc/meminfo") -> Optional[int]:
    try:
        with open(path, encoding="ascii") as handle:
            for line in handle:
                if line.startswith("MemTotal:"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def cpu_available_memory() -> int:
    """GenAI ``get_available_cpu_memory``: the machine's total memory."""
    total = _meminfo_total()
    if total is not None:
        return total
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return 2**63 - 1


def gpu_available_memory(core: ov.Core, device: str, num_cache_tensors: int) -> int:
    """GenAI ``get_available_gpu_memory``."""
    statistics = core.get_property(device, "GPU_MEMORY_STATISTICS")
    used = sum(int(statistics.get(kind, 0)) for kind in ("cl_mem", "usm_device"))
    if str(core.get_property(device, "DEVICE_TYPE")).endswith("INTEGRATED"):
        used += int(statistics.get("usm_host", 0))
    used = int(used * GPU_USED_MEMORY_THRESHOLD)
    total = int(core.get_property(device, "GPU_DEVICE_TOTAL_MEM_SIZE"))
    max_alloc = int(core.get_property(device, "GPU_DEVICE_MAX_ALLOC_MEM_SIZE"))
    return max(0, min(total - used, max_alloc * max(1, num_cache_tensors)))


# ------------------------------------------------------------------------------------------------- allocation
class PagedCache:
    """The cache tensors of one compiled paged model, bound to its infer request.

    ``reserve`` / ``grow_for`` size the block caches; ``clear`` frees them (a dynamic cache between requests).
    The linear-attention tables hold one row and are allocated once.
    """

    def __init__(
        self,
        layout: CacheLayout,
        request: ov.InferRequest,
        context: Optional[ov.RemoteContext] = None,
        fixed_blocks: Optional[int] = None,
        available_memory: Optional[Callable[[], int]] = None,
    ):
        self.layout = layout
        self.request = request
        self.context = context
        self.fixed_blocks = fixed_blocks
        self.available_memory = available_memory
        self.num_blocks = 0
        self.caches: Dict[str, ov.Tensor] = {}
        self.tables: Dict[str, ov.Tensor] = {}
        for table in layout.tables:
            tensor = self._new_tensor(table, 1)
            self.tables[table.name] = tensor
            request.set_tensor(table.port, tensor)
        if fixed_blocks is not None and fixed_blocks > 0:
            self._resize(fixed_blocks)

    @property
    def fixed(self) -> bool:
        return self.fixed_blocks is not None

    @property
    def capacity_tokens(self) -> int:
        return self.num_blocks * self.layout.block_size

    @property
    def allocated_bytes(self) -> int:
        """Bytes of every cache tensor currently allocated (blocks and linear-attention rows)."""
        return sum(int(t.get_byte_size()) for t in self.caches.values()) + sum(int(t.get_byte_size()) for t in self.tables.values())

    def _new_tensor(self, cache: CacheInput, rows: int) -> ov.Tensor:
        if self.context is not None:
            return self.context.create_tensor(cache.element_type, cache.shape(rows), {})
        return ov.Tensor(cache.element_type, cache.shape(rows))

    def _copy_prefix(self, old: ov.Tensor, new: ov.Tensor) -> None:
        """The old blocks into the first blocks of ``new``."""
        if self.context is not None:
            end = list(old.get_shape())
            ov.RemoteTensor(new, ov.Coordinate([0] * len(end)), ov.Coordinate(end)).copy_from(old)
            return
        size = int(old.get_byte_size())
        source = np.asarray(old.data).reshape(-1).view(np.uint8)
        target = np.asarray(new.data).reshape(-1).view(np.uint8)
        target[:size] = source[:size]

    def _resize(self, num_blocks: int) -> None:
        for cache in self.layout.block_caches:
            tensor = self._new_tensor(cache, num_blocks)
            old = self.caches.get(cache.name)
            if old is not None and self.num_blocks > 0:
                self._copy_prefix(old, tensor)
            self.caches[cache.name] = tensor
            self.request.set_tensor(cache.port, tensor)
        self.num_blocks = num_blocks

    def reserve(self, tokens: int) -> None:
        """Make room for ``tokens`` cached tokens in one allocation (a dynamic cache), or check a fixed one."""
        self.grow_for(tokens, step_tokens=0)

    def grow_for(self, tokens: int, step_tokens: int = GROWTH_TOKENS) -> None:
        """Capacity for ``tokens`` cached tokens. A dynamic cache grows to at least ``step_tokens`` more than it
        had, as far as available memory allows; a fixed one raises ``CacheCapacityError``."""
        needed = self.layout.blocks_for(tokens)
        if needed <= self.num_blocks:
            return
        if self.fixed:
            raise CacheCapacityError(
                f"The sequence needs {tokens} cached tokens; the reserved cache holds {self.capacity_tokens} "
                f"({self.num_blocks} blocks of {self.layout.block_size})"
            )
        target = max(needed, self.num_blocks + self.layout.blocks_for(step_tokens)) if self.num_blocks else needed
        if self.available_memory is not None:
            spare = self.available_memory()
            affordable = self.num_blocks + spare // max(1, self.layout.kv_block_bytes)
            if affordable < needed:
                raise CacheCapacityError(
                    f"The sequence needs {tokens} cached tokens ({needed} blocks); device memory allows {affordable}"
                )
            target = min(target, affordable)
        self._resize(target)

    def clear(self) -> None:
        """Free the block caches (a dynamic cache, between requests): the request is rebound to empty tensors so it
        holds no reference to the old ones."""
        if self.fixed or self.num_blocks == 0:
            return
        for cache in self.layout.block_caches:
            empty = self._new_tensor(cache, 0)
            self.caches[cache.name] = empty
            self.request.set_tensor(cache.port, empty)
        self.num_blocks = 0

    def zero_tables(self) -> None:
        """A new sequence starts from a zero linear-attention state (GenAI queues the same zeroing before a
        sequence's first step: the paged kernels read the row even at past_len 0)."""
        for tensor in self.tables.values():
            if self.context is not None:
                zero = ov.Tensor(tensor.get_element_type(), tensor.get_shape())
                np.asarray(zero.data).reshape(-1).view(np.uint8)[...] = 0
                tensor.copy_from(zero)
            else:
                np.asarray(tensor.data).reshape(-1).view(np.uint8)[...] = 0

    def release(self) -> None:
        self.caches.clear()
        self.tables.clear()
        self.num_blocks = 0
