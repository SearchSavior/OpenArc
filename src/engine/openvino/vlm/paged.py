"""Paged execution of an exported VLM language model with the OpenVINO Python API.

The optimum-intel ``openvino_language_model.xml`` is a stateful model (KV cache, and for hybrid models
conv / gated-delta states, held in ``ReadValue``/``Assign`` pairs). Before compiling, it goes through two rewrites
(``prepare_model_for_paged_attention``):

1. ``SDPAToPagedAttention`` (exposed as ``paged_attention_transformation``) with score aggregation allowed.
   The states become explicit cache inputs and the attention / linear-attention ops become their paged
   kernels: ``PagedAttentionExtension``, ``PagedSparseAttention`` + ``PagedQSAIndexer`` (qwen4),
   ``PagedGatedDeltaNet`` and ``PagedCausalConv1D`` (qwen3.5 / qwen4 / lfm3 / minicpm-v 4.7).
2. A ``Gather`` of ``sampled_tokens_indices`` in front of the LM head the architecture's ``LMHead`` locates, so a
   prefill only computes the logits of the tokens that are sampled.

The architecture's ``ModelDescription`` says what the compiled model must take, and the load checks it: the
inputs a ``PagedStep`` carries (``position_ids`` in the description's layout, and the architecture's
``LMInput`` members), the cache kinds of its states, and nothing else beyond the paging inputs this runtime fills.

The cache (``kv_cache``) is read off the compiled model and reserved once, for ``max_model_len`` tokens: block caches
paged on dim 0, linear-attention tables one row for the sequence. Each linear-attention paging group (inputs
``<prefix>block_indices``, ``<prefix>block_indices_begins``, ``<prefix>past_lens``, ``<prefix>cache_interval``,
found by the ``block_indices_begins`` suffix) reads and writes the sequence's row, with ``cache_interval`` 0 (no
intermediate snapshots).

This runtime drives one sequence at a time. Inputs are bound by any of a port's tensor names: the transformation
can leave a generated name first (lfm3's ``position_ids`` port is listed as ``309``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, FrozenSet, Mapping, Optional

import numpy as np
import openvino as ov
from openvino import opset13 as ops

from src.engine.openvino.vlm.architecture import (
    Architecture,
    LMHead,
    ModelDescription,
    State,
    UnsupportedModelError,
    language_inputs,
    language_states,
)
from src.engine.openvino.vlm.errors import ContextLengthError
from src.engine.openvino.vlm.kv_cache import (
    CacheLayout,
    DeviceMemory,
    PagedCache,
    device_memory,
    plan_reservation,
)

logger = logging.getLogger(__name__)

_LA_GROUP_SUFFIX = "block_indices_begins"

#: Paging inputs this runtime fills (``score_aggregation_window`` only where the export's attention takes it).
PAGING_INPUTS = ("past_lens", "subsequence_begins", "block_indices", "block_indices_begins", "max_context_len", "sampled_tokens_indices")
OPTIONAL_PAGING_INPUTS = ("score_aggregation_window",)
LA_GROUP_INPUTS = ("block_indices", "block_indices_begins", "past_lens", "cache_interval")
EMBEDS = "inputs_embeds"
POSITIONS = "position_ids"


def prepare_model_for_paged_attention(model: ov.Model, head: LMHead = LMHead.MATMUL) -> ov.Model:
    """``SDPAToPagedAttention`` + gather-before-matmul, with the arguments a continuous-batching pipeline uses when
    cache eviction, cache rotation, XAttention and adaptive R-KV are off. ``head`` locates the LM-head ``MatMul``."""
    from openvino._offline_transformations import paged_attention_transformation

    paged_attention_transformation(
        model,
        use_block_indices_inputs=False,
        use_score_outputs=False,
        allow_score_aggregation=True,
        allow_cache_rotation=False,
        allow_xattention=False,
        allow_adaptive_rkv=False,
    )
    model.validate_nodes_and_infer_types()
    matmul = head.find(model.output("logits"))
    # PagedAttention puts every token on axis 0 of the [tokens, 1, hidden] states the head multiplies.
    indices = ops.parameter(ov.PartialShape([-1]), ov.Type.i64, name="sampled_tokens_indices")
    indices.output(0).get_tensor().set_names({"sampled_tokens_indices"})
    gather = ops.gather(matmul.input_value(0), indices, ops.constant(np.array([0], dtype=np.int64)))
    matmul.input(0).replace_source_output(gather.output(0))
    model.add_parameters([indices])
    model.validate_nodes_and_infer_types()
    return model


@dataclass
class _LinearAttentionGroup:
    prefix: str


@dataclass
class PagedStep:
    """Inputs of one forward call for one sequence.

    ``inputs_embeds``: [T, hidden]. ``inputs``: ``position_ids`` ([T], or [rows, T] for M-RoPE) and the
    architecture's language-model inputs, already in the PA layout (``token_type_ids`` [T, 1] / ``visual_pos_masks``
    [1, T] / ``deepstack_visual_embeds`` [layers, N, hidden] / ``per_layer_inputs`` and ``ngram_embeddings``
    [T, 1, layers, dim]).
    """

    inputs_embeds: np.ndarray
    inputs: Dict[str, np.ndarray] = field(default_factory=dict)


class PagedLanguageModel:
    """A compiled paged language model and its caches, driven one sequence at a time.

    ``forward`` appends ``T`` new tokens after ``past_len`` cached ones and returns the logits of the last
    ``num_sampled`` of them. ``past_len=0`` starts a new sequence in the same cache.

    :param model: The export's stateful language model (``architecture.detect`` may have read it already).
    :param architecture: What the model is; the load refuses a graph its description does not admit.
    :param max_model_len: Tokens the cache is reserved for, at load (``kv_cache.plan_reservation``).
    :param fit_to_memory: Reserve for fewer tokens when ``max_model_len`` does not fit (``"auto"``).
    :param memory: What the device can give the cache; measured after compilation by default (tests pass their own).
    """

    def __init__(
        self,
        model: ov.Model,
        core: ov.Core,
        architecture: Architecture,
        device: str = "CPU",
        properties: Optional[Mapping] = None,
        max_model_len: int = 4096,
        fit_to_memory: bool = False,
        memory: Optional[Callable[[], DeviceMemory]] = None,
    ):
        description = architecture.description
        self.architecture = architecture
        #: The architecture's language-model inputs this export takes (``LMInput`` values).
        self.inputs: FrozenSet[str] = language_inputs(model)
        self.states: FrozenSet[str] = language_states(model)
        problems = [f"language model {d}" for d in description.lm_inputs.differences(self.inputs)]
        problems += [f"cache states {d}" for d in description.states.differences(self.states)]
        if problems:
            raise UnsupportedModelError(f"The language model is not {architecture.name}'s: {'; '.join(problems)}")

        prepare_model_for_paged_attention(model, description.lm_head)
        self.compiled = core.compile_model(model, device, dict(properties or {}))
        self.request = self.compiled.create_infer_request()
        devices = list(self.compiled.get_property("EXECUTION_DEVICES"))
        self.is_gpu = bool(devices) and all("GPU" in d for d in devices)
        context = self.compiled.get_context() if self.is_gpu else None

        self._ports: Dict[str, ov.Output] = {name: port for port in self.compiled.inputs for name in port.get_names()}
        self.input_names = set(self._ports)
        self.layout = CacheLayout.from_ports(list(self.compiled.inputs))
        self.block_size = self.layout.block_size
        la_prefixes = sorted({n[: -len(_LA_GROUP_SUFFIX)] for n in self._ports if n.endswith(_LA_GROUP_SUFFIX) and n != _LA_GROUP_SUFFIX})
        self._la_groups = [_LinearAttentionGroup(prefix) for prefix in la_prefixes]
        #: What a ``PagedStep`` carries besides ``inputs_embeds``.
        self.step_inputs = frozenset({POSITIONS, *self.inputs})
        self._paging = [n for n in PAGING_INPUTS + OPTIONAL_PAGING_INPUTS if n in self._ports]
        self._check(description)

        probe = memory or (lambda: device_memory(core, devices[0] if devices else device))
        self.max_model_len = plan_reservation(self.layout, max_model_len, probe(), fit_to_memory)
        self.cache = PagedCache(self.layout, self.request, self.max_model_len, context)
        logger.info(
            "Reserved the cache for max_model_len=%d: %d blocks of %d tokens, %d bytes",
            self.max_model_len, self.cache.num_blocks, self.block_size, self.cache.allocated_bytes,
        )

        self._buffers: Dict[str, np.ndarray] = {}
        self._logits_port = self.compiled.output("logits")
        self.vocab_size = self._logits_port.get_partial_shape()[-1].get_length()

    def _check(self, description: ModelDescription) -> None:
        """Refuse a compiled model whose inputs are not those of ``description``."""
        problems = []
        position = self._ports.get(POSITIONS)
        rows = description.position_rows
        expected = [-1] if rows == 0 else [rows, -1]
        if position is None:
            problems.append("takes no position_ids")
        else:
            shape = position.get_partial_shape()
            got = [d.get_length() if d.is_static else -1 for d in shape] if shape.rank.is_static else None
            if got != expected:
                problems.append(f"takes position_ids {shape}, the description lays them out as {expected}")
        missing = [n for n in PAGING_INPUTS if n not in self._ports]
        if missing:
            problems.append(f"lacks the paging inputs {missing}")
        caches = {name.rsplit(".", 1)[0] for name in (c.name for c in self.layout.block_caches + self.layout.tables)}
        expected_caches = {State(kind).cache for kind in self.states}
        if caches != expected_caches:
            problems.append(f"has cache inputs {sorted(caches)}, its states make {sorted(expected_caches)}")
        known = {EMBEDS, *self.step_inputs, *PAGING_INPUTS, *OPTIONAL_PAGING_INPUTS}
        known |= {g.prefix + suffix for g in self._la_groups for suffix in LA_GROUP_INPUTS}
        known |= {c.name for c in self.layout.block_caches + self.layout.tables}
        for port in self.compiled.inputs:
            if not port.get_names() & known:
                problems.append(f"takes an input this runtime does not fill: {sorted(port.get_names())}")
        for name in (EMBEDS, *self.step_inputs):
            if name not in self._ports:
                problems.append(f"lacks the input {name}")
        if problems:
            raise UnsupportedModelError(f"The paged {self.architecture.name} language model " + "; ".join(problems))

    @property
    def num_blocks(self) -> int:
        return self.cache.num_blocks

    # --------------------------------------------------------------------------------------------- inputs
    def _set(self, name: str, value: np.ndarray) -> None:
        """Copy into a persistent host buffer bound to the request; rebind only when the shape changes."""
        port = self._ports[name]
        value = np.asarray(value, dtype=port.get_element_type().to_dtype(), order="C")
        key = port.get_any_name()
        buffer = self._buffers.get(key)
        if buffer is None or buffer.shape != value.shape:
            buffer = np.array(value, copy=True, order="C")
            self._buffers[key] = buffer
            self.request.set_tensor(port, ov.Tensor(buffer, shared_memory=True))
        else:
            np.copyto(buffer, value)

    def forward(self, step: PagedStep, past_len: int, num_sampled: int = 1) -> np.ndarray:
        """Run ``T = len(step.inputs_embeds)`` new tokens; returns float32 logits [num_sampled, vocab]."""
        tokens = int(step.inputs_embeds.shape[0])
        if tokens == 0:
            raise ValueError("forward() needs at least one token")
        total = past_len + tokens
        if total > self.max_model_len:
            raise ContextLengthError(f"{total} tokens exceed max_model_len={self.max_model_len}")
        given = set(step.inputs)
        if given != self.step_inputs:
            raise ValueError(f"The language model takes {sorted(self.step_inputs)}, the step gives {sorted(given)}")
        num_blocks = math.ceil(total / self.block_size)
        num_sampled = max(1, min(num_sampled, tokens))

        self._set(EMBEDS, step.inputs_embeds)
        for name, value in step.inputs.items():
            self._set(name, value)
        paging = {
            "past_lens": np.array([past_len], dtype=np.int32),
            "subsequence_begins": np.array([0, tokens], dtype=np.int32),
            "block_indices": np.arange(num_blocks, dtype=np.int32),
            "block_indices_begins": np.array([0, num_blocks], dtype=np.int32),
            "max_context_len": np.array(total, dtype=np.int32),
            # No cache eviction: an empty window disables score aggregation.
            "score_aggregation_window": np.zeros([0], dtype=np.int32),
            "sampled_tokens_indices": np.arange(tokens - num_sampled, tokens, dtype=np.int64),
        }
        for name in self._paging:
            self._set(name, paging[name])
        if past_len == 0:
            self.cache.zero_tables()
        for group in self._la_groups:
            self._set(group.prefix + "block_indices", np.array([0, 0], dtype=np.int32))
            self._set(group.prefix + "block_indices_begins", np.array([0, 2], dtype=np.int32))
            self._set(group.prefix + "past_lens", np.array([past_len], dtype=np.int32))
            self._set(group.prefix + "cache_interval", np.array([0], dtype=np.int32))
        self.request.infer()
        logits = self.request.get_tensor(self._logits_port).data
        return np.array(logits.reshape(-1, self.vocab_size)[-num_sampled:], dtype=np.float32)

    def release(self) -> None:
        self.cache.release()
        self._buffers.clear()
        self.request = None
        self.compiled = None
