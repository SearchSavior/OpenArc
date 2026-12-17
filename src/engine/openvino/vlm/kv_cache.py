"""The paged cache of one sequence: its layout, its length limit, and the one reservation made at load.

* Layout (``CacheLayout.from_ports``), read off the compiled model: ``*cache.N`` inputs (``key_cache``,
  ``value_cache``, the QSA ``index_key_cache`` / ``index_block_rope_cache`` / ``block_index_keys_cache``) are paged
  by block on dim 0; ``*_table.N`` inputs (``conv_state_table``, ``gated_delta_state_table``) hold the sequence's
  linear-attention state in one row. A block or row costs the bytes of the port's shape without dim 0 at the
  compiled element type (a quantized CPU cache packs its scales into that shape). The tokens per block are the
  plugin's choice, read off the value cache's dim 2.
* Length (``max_model_len``, vLLM's semantics): prompt + generated tokens. By default the model's own limit from its
  config (``derive_max_model_len``); a larger value is refused. ``"auto"`` / ``-1`` takes the model's limit, or the
  longest that fits in free memory.
* Reservation (``plan_reservation``): the blocks for ``max_model_len`` tokens and the linear-attention row are
  allocated once, at load, and kept until unload; a reservation larger than the device's free memory fails the load
  with the length that would fit. Requests never allocate: one whose prompt does not fit is refused, and its
  generation is capped at what is left (``generation_limit``).
"""

from __future__ import annotations

import math
import os
import re
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple, Union

import numpy as np
import openvino as ov

from src.engine.openvino.vlm.errors import ContextLengthError

GIB = 1024**3
AUTO = -1  # ``max_model_len`` "auto": the model's limit, or the longest that fits in memory

BLOCK_CACHE_RE = re.compile(r".*cache\.\d+$")
LA_TABLE_RE = re.compile(r".*_table\.\d+$")
#: Block caches whose dim 2 is the token axis of a block (the key cache's can carry packed scales or be transposed).
TOKEN_AXIS_CACHES = ("value_cache.", "index_key_cache.")

#: Config keys that bound the sequence length; the smallest present wins (vLLM ``_get_and_verify_max_len``).
LENGTH_KEYS = (
    "max_position_embeddings",
    "n_positions",
    "max_seq_len",
    "seq_length",
    "model_max_length",
    "max_target_positions",
    "max_sequence_length",
    "max_seq_length",
    "seq_len",
)
#: Sections holding a multimodal model's language-model config.
TEXT_SECTIONS = ("text_config", "llm_config", "language_config")
#: RoPE scaling types whose ``factor`` does not extend the configured length (it already is the extended one).
UNSCALED_ROPE_TYPES = frozenset({"su", "longrope", "llama3", "yarn", "deepseek_yarn", "deepseek_llama_scaling"})
DEFAULT_MAX_MODEL_LEN = 2048  # a config that bounds nothing
_SUFFIXES = {"k": 10**3, "m": 10**6, "g": 10**9, "t": 10**12, "K": 2**10, "M": 2**20, "G": 2**30, "T": 2**40}


class CacheMemoryError(RuntimeError):
    """The cache for ``max_model_len`` tokens does not fit in the device's free memory."""


# ------------------------------------------------------------------------------------------------- max_model_len
def parse_max_model_len(value: Union[int, str, None]) -> Optional[int]:
    """``None`` (the model's limit), a positive int, ``"32k"`` (decimal) / ``"32K"`` (binary) suffixes, or
    ``"auto"`` / ``-1`` (``AUTO``)."""
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError(f"max_model_len must be a token count, got {value!r}")
    if isinstance(value, int):
        number = value
    else:
        text = str(value).strip()
        if text.lower() == "auto":
            return AUTO
        multiplier = _SUFFIXES.get(text[-1:]) if text else None
        try:
            if multiplier is None:
                number = int(text)
            elif text[-1].isupper():
                number = int(text[:-1]) * multiplier
            else:
                number = int(float(text[:-1]) * multiplier)
        except ValueError:
            raise ValueError(f"max_model_len {value!r} is not a token count ('32768', '32k', '1M' or 'auto')") from None
    if number == AUTO:
        return AUTO
    if number <= 0:
        raise ValueError(f"max_model_len must be positive (or 'auto' / -1), got {value!r}")
    return number


def text_config(config: Mapping[str, Any]) -> Mapping[str, Any]:
    return next((config[s] for s in TEXT_SECTIONS if isinstance(config.get(s), Mapping)), config)


def _rope_factor(config: Mapping[str, Any]) -> float:
    rope = config.get("rope_scaling") or config.get("rope_parameters") or {}
    if not isinstance(rope, Mapping) or "factor" not in rope:
        return 1.0
    kind = rope.get("rope_type", rope.get("type"))
    return 1.0 if kind in UNSCALED_ROPE_TYPES else float(rope["factor"])


def derive_max_model_len(config: Mapping[str, Any]) -> int:
    """The model's own length limit: the smallest length key of its language-model config, times a RoPE scaling
    factor that extends it (vLLM's rules); 2048 when the config bounds nothing."""
    text = text_config(config)
    lengths = [int(text[k]) for k in LENGTH_KEYS if isinstance(text.get(k), (int, float)) and not isinstance(text.get(k), bool) and text[k] > 0]
    if not lengths:
        return DEFAULT_MAX_MODEL_LEN
    return int(min(lengths) * _rope_factor(text))


def resolve_max_model_len(requested: Union[int, str, None], derived: int) -> Tuple[int, bool]:
    """``(tokens, fit_to_memory)``. A value above the model's limit is refused unless
    ``OPENARC_ALLOW_LONG_MAX_MODEL_LEN=1``: past its trained length a RoPE model produces garbage."""
    tokens = parse_max_model_len(requested)
    if tokens is None:
        return derived, False
    if tokens == AUTO:
        return derived, True
    if tokens > derived and os.environ.get("OPENARC_ALLOW_LONG_MAX_MODEL_LEN") != "1":
        raise ValueError(
            f"max_model_len={tokens} is greater than the model's maximum length ({derived}, from its config.json). "
            "Set OPENARC_ALLOW_LONG_MAX_MODEL_LEN=1 to allow it anyway."
        )
    return tokens, False


def generation_limit(prompt_tokens: int, max_new_tokens: Optional[int], max_model_len: int) -> int:
    """Tokens a request may generate: what it asked for (everything left when it did not ask), capped at
    ``max_model_len - prompt_tokens``. A prompt that leaves no room to generate is refused."""
    if prompt_tokens >= max_model_len:
        raise ContextLengthError(f"Input length ({prompt_tokens}) exceeds model's maximum context length ({max_model_len}).")
    room = max_model_len - prompt_tokens
    return room if max_new_tokens is None else max(0, min(int(max_new_tokens), room))


# ------------------------------------------------------------------------------------------------- layout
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


def _cache_input(name: str, port: ov.Output) -> CacheInput:
    shape = port.get_partial_shape()
    if shape.rank.is_dynamic or shape.rank.get_length() < 2:
        raise RuntimeError(f"cache input {name} must have a static rank of at least 2, got {shape}")
    axes = range(1, shape.rank.get_length())
    if any(shape[axis].is_dynamic for axis in axes):
        raise RuntimeError(f"cache input {name} must be static past dim 0 (read it off the compiled model), got {shape}")
    return CacheInput(name, port, port.get_element_type(), tuple(shape[axis].get_length() for axis in axes))


@dataclass
class CacheLayout:
    """The cache inputs of a compiled paged model and what one block / one sequence row of them costs."""

    block_caches: List[CacheInput]
    tables: List[CacheInput]
    block_size: int

    @classmethod
    def from_ports(cls, ports: Sequence[ov.Output]) -> "CacheLayout":
        named = [(canonical_name(port), port) for port in ports]
        block_caches = [_cache_input(name, port) for name, port in named if BLOCK_CACHE_RE.match(name)]
        tables = [_cache_input(name, port) for name, port in named if LA_TABLE_RE.match(name)]
        tokens = {c.name: c.row_shape[1] for c in block_caches if c.name.startswith(TOKEN_AXIS_CACHES) and len(c.row_shape) >= 2}
        sizes = set(tokens.values())
        if len(sizes) > 1:
            raise RuntimeError(f"The cache inputs disagree on tokens per block: {tokens}")
        if block_caches and not sizes:
            raise RuntimeError(f"No value cache to read the block size from: {[c.name for c in block_caches]}")
        return cls(block_caches, tables, sizes.pop() if sizes else 1)

    @property
    def kv_block_bytes(self) -> int:
        """Bytes of one block across every paged cache input."""
        return sum(c.row_bytes for c in self.block_caches)

    @property
    def la_row_bytes(self) -> int:
        """Bytes of one sequence's linear-attention state across every table."""
        return sum(t.row_bytes for t in self.tables)

    @property
    def largest_block_row(self) -> int:
        """Bytes per block of the largest block cache tensor (a device can cap one allocation)."""
        return max((c.row_bytes for c in self.block_caches), default=0)

    def blocks_for(self, tokens: int) -> int:
        return math.ceil(tokens / self.block_size)

    def bytes_for(self, tokens: int) -> int:
        """Bytes of a cache for ``tokens`` tokens: whole blocks and the linear-attention row."""
        return self.blocks_for(tokens) * self.kv_block_bytes + self.la_row_bytes

    def max_tokens_for(self, available_bytes: int, max_allocation: Optional[int] = None) -> int:
        """The longest sequence a cache of ``available_bytes`` holds, each tensor at most ``max_allocation`` bytes
        (0 when not even one block fits)."""
        spare = available_bytes - self.la_row_bytes
        if spare < 0:
            return 0
        if not self.block_caches:
            return 2**62  # nothing grows with the sequence
        blocks = spare // self.kv_block_bytes
        if max_allocation is not None:
            blocks = min(blocks, max_allocation // self.largest_block_row)
        return blocks * self.block_size


# ------------------------------------------------------------------------------------------------- device memory
@dataclass(frozen=True)
class DeviceMemory:
    """What a device can give the cache: free bytes, and the most one allocation may hold (``None``: no cap)."""

    free_bytes: int
    max_allocation: Optional[int] = None


def _meminfo(field: str, path: str = "/proc/meminfo") -> Optional[int]:
    try:
        with open(path, encoding="ascii") as handle:
            for line in handle:
                if line.startswith(field + ":"):
                    return int(line.split()[1]) * 1024
    except (OSError, ValueError, IndexError):
        return None
    return None


def cpu_memory(core: ov.Core, device: str) -> DeviceMemory:
    """Free host memory (``MemAvailable``: what can be allocated without swapping), measured after compilation."""
    available = _meminfo("MemAvailable")
    if available is None:
        available = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_AVPHYS_PAGES")
    return DeviceMemory(available)


def gpu_memory(core: ov.Core, device: str) -> DeviceMemory:
    """Device memory the plugin has not allocated (weights and kernels are, once compiled), and its
    single-allocation limit."""
    statistics = dict(core.get_property(device, "GPU_MEMORY_STATISTICS"))
    used = sum(int(value) for value in statistics.values())
    total = int(core.get_property(device, "GPU_DEVICE_TOTAL_MEM_SIZE"))
    return DeviceMemory(max(0, total - used), int(core.get_property(device, "GPU_DEVICE_MAX_ALLOC_MEM_SIZE")))


#: Device family (the execution device without its index) -> memory probe.
MEMORY_PROBES: Dict[str, Callable[[ov.Core, str], DeviceMemory]] = {"CPU": cpu_memory, "GPU": gpu_memory}


def device_memory(core: ov.Core, device: str) -> DeviceMemory:
    family = device.split(".")[0]
    if family not in MEMORY_PROBES:
        raise RuntimeError(f"No memory probe for device {device}; known: {sorted(MEMORY_PROBES)}")
    return MEMORY_PROBES[family](core, device)


# ------------------------------------------------------------------------------------------------- reservation
def _gib(num_bytes: int) -> str:
    return f"{num_bytes / GIB:.2f}"


def plan_reservation(layout: CacheLayout, max_model_len: int, memory: DeviceMemory, fit_to_memory: bool = False) -> int:
    """The length to reserve the cache for: ``max_model_len`` when it fits, the longest that fits when
    ``fit_to_memory``; otherwise ``CacheMemoryError`` naming the length that would fit."""
    fits = layout.max_tokens_for(memory.free_bytes, memory.max_allocation)
    if max_model_len <= fits:
        return max_model_len
    if fit_to_memory and fits > 0:
        return fits
    limit = f", at most {_gib(memory.max_allocation)} GiB per cache tensor" if memory.max_allocation is not None else ""
    message = (
        f"To serve one request of max_model_len={max_model_len} tokens, {_gib(layout.bytes_for(max_model_len))} GiB "
        f"of cache is needed, which is more than the free device memory ({_gib(memory.free_bytes)} GiB{limit})."
    )
    if fits > 0:
        message += f" Based on the free memory, the estimated maximum model length is {fits}."
    raise CacheMemoryError(message + " Decrease max_model_len, set it to 'auto', or quantize the cache (KV_CACHE_PRECISION).")


# ------------------------------------------------------------------------------------------------- allocation
class PagedCache:
    """Every cache tensor of one compiled paged model, allocated once for ``tokens`` tokens and bound to its request."""

    def __init__(self, layout: CacheLayout, request: ov.InferRequest, tokens: int, context: Optional[ov.RemoteContext] = None):
        self.layout = layout
        self.context = context
        self.num_blocks = layout.blocks_for(tokens) if layout.block_caches else 0
        self.caches: Dict[str, ov.Tensor] = {}
        self.tables: Dict[str, ov.Tensor] = {}
        for cache, rows, tensors in [(c, self.num_blocks, self.caches) for c in layout.block_caches] + [(t, 1, self.tables) for t in layout.tables]:
            tensors[cache.name] = self._new_tensor(cache, rows)
            request.set_tensor(cache.port, tensors[cache.name])
        # A device table is zeroed by copying from a host tensor of zeros.
        self._zeros = {n: ov.Tensor(t.get_element_type(), t.get_shape()) for n, t in self.tables.items()} if context is not None else {}
        for zeros in self._zeros.values():
            np.asarray(zeros.data).reshape(-1).view(np.uint8)[...] = 0

    @property
    def capacity_tokens(self) -> int:
        return self.num_blocks * self.layout.block_size

    @property
    def allocated_bytes(self) -> int:
        return sum(int(t.get_byte_size()) for t in (*self.caches.values(), *self.tables.values()))

    def _new_tensor(self, cache: CacheInput, rows: int) -> ov.Tensor:
        if self.context is not None:
            return self.context.create_tensor(cache.element_type, cache.shape(rows), {})
        return ov.Tensor(cache.element_type, cache.shape(rows))

    def zero_tables(self) -> None:
        """A new sequence starts from a zero linear-attention state: the paged kernels read the row even at
        past_len 0."""
        for name, tensor in self.tables.items():
            if self.context is not None:
                tensor.copy_from(self._zeros[name])
            else:
                np.asarray(tensor.data).reshape(-1).view(np.uint8)[...] = 0

    def release(self) -> None:
        self.caches.clear()
        self.tables.clear()
        self._zeros.clear()
        self.num_blocks = 0
