"""Paged execution of an exported VLM language model with the OpenVINO Python API.

The optimum-intel ``openvino_language_model.xml`` is a stateful model (KV cache, and for hybrid models
conv / gated-delta states, held in ``ReadValue``/``Assign`` pairs). Before compiling, it goes through the
two rewrites the OpenVINO GenAI continuous-batching pipeline applies (``prepare_model_for_paged_attention``):

1. ``SDPAToPagedAttention`` (exposed as ``paged_attention_transformation``) with score aggregation allowed.
   The states become explicit cache inputs and the attention / linear-attention ops become their paged
   kernels: ``PagedAttentionExtension``, ``PagedSparseAttention`` + ``PagedQSAIndexer`` (qwen4),
   ``PagedGatedDeltaNet`` and ``PagedCausalConv1D`` (qwen3.5 / qwen4 / lfm3).
2. A ``Gather`` of ``sampled_tokens_indices`` in front of the LM head (``apply_gather_before_matmul_transformation``),
   so a prefill only computes the logits of the tokens that are sampled.

The cache inputs are laid out, sized and reserved the way GenAI's cache managers do it (``kv_cache``): block caches
paged on dim 0 (32 tokens a block on CPU, 16 on GPU, 256 with XAttention), linear-attention tables one row per
sequence. Each linear-attention paging group (inputs ``<prefix>block_indices``, ``<prefix>block_indices_begins``,
``<prefix>past_lens``, ``<prefix>cache_interval``; discovered the way GenAI's ``ModelRunner`` does, from the
``block_indices_begins`` suffix) reads and writes the sequence's row, with ``cache_interval`` 0 (no intermediate
snapshots).

This runtime drives one sequence at a time. Inputs are bound by any of a port's tensor names: the transformation
can leave a generated name first (lfm3's ``position_ids`` port is listed as ``309``).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Callable, Dict, Mapping, Optional

import numpy as np
import openvino as ov
from openvino import opset13 as ops

from src.engine.openvino.vlm.kv_cache import (
    BLOCK_CACHE_RE,
    LA_TABLE_RE,
    CacheBudget,
    CacheLayout,
    PagedCache,
    cpu_available_memory,
    gpu_available_memory,
    plan_kv_blocks,
)

logger = logging.getLogger(__name__)

_LA_GROUP_SUFFIX = "block_indices_begins"

# PA inputs this runtime fills itself; anything else must be supplied through ``extra_inputs``.
_CORE_INPUTS = {
    "inputs_embeds",
    "input_ids",
    "position_ids",
    "past_lens",
    "subsequence_begins",
    "block_indices",
    "block_indices_begins",
    "max_context_len",
    "score_aggregation_window",
    "sampled_tokens_indices",
}


def _find_lm_head(model: ov.Model):
    """The LM-head MatMul feeding ``logits`` (GenAI ``find_llm_matmul``) and the axis tokens live on after PA."""
    logits = model.output(0)
    for output in model.outputs:
        if "logits" in output.get_names():
            logits = output
            break
    node = logits.get_node().input_value(0).get_node()
    gather_axis = 0  # PagedAttention moves all tokens to the batch dimension
    kind = node.get_type_name()
    if kind == "MatMul":
        return node, gather_axis
    if kind == "Add":
        inner = node.input_value(0).get_node()
        return (inner, gather_axis) if inner.get_type_name() == "MatMul" else (None, gather_axis)
    if kind == "Transpose":
        order = node.input_value(1).get_node()
        inner = node.input_value(0).get_node()
        if inner.get_type_name() == "MatMul" and order.get_type_name() == "Constant":
            return inner, int(order.get_vector()[gather_axis])
        return None, gather_axis
    if kind == "Multiply":  # MatMul -> [Multiply ->] Divide -> Tanh -> Multiply (logit soft-capping, gemma)
        cursor = node.input_value(0).get_node()
        if cursor.get_type_name() == "Tanh":
            cursor = cursor.input_value(0).get_node()
            if cursor.get_type_name() == "Divide":
                cursor = cursor.input_value(0).get_node()
                if cursor.get_type_name() == "Multiply":
                    cursor = cursor.input_value(0).get_node()
                if cursor.get_type_name() == "MatMul":
                    return cursor, gather_axis
    if kind == "Convert":
        inner = node.input_value(0).get_node()
        if inner.get_type_name() == "MatMul":
            return inner, gather_axis
    return None, gather_axis


def prepare_model_for_paged_attention(model: ov.Model) -> ov.Model:
    """``SDPAToPagedAttention`` + gather-before-matmul, with the arguments the continuous-batching pipeline uses
    when cache eviction, cache rotation, XAttention and adaptive R-KV are off."""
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
    matmul, axis = _find_lm_head(model)
    if matmul is not None and matmul.input(0).get_partial_shape().rank.get_length() == 3:
        indices = ops.parameter(ov.PartialShape([-1]), ov.Type.i64, name="sampled_tokens_indices")
        indices.output(0).get_tensor().set_names({"sampled_tokens_indices"})
        gather = ops.gather(matmul.input_value(0), indices, ops.constant(np.array([axis], dtype=np.int64)))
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

    ``inputs_embeds``: [T, hidden]. ``position_ids``: [T] or [rows, T] (M-RoPE). ``extra_inputs``: model-specific
    inputs, already in the PA layout (``token_type_ids`` [T, 1] / ``visual_pos_masks`` [1, T] / ``deepstack_visual_embeds``
    [layers, N, hidden] / ``per_layer_inputs`` and ``ngram_embeddings`` [T, 1, layers, dim]).
    """

    inputs_embeds: np.ndarray
    position_ids: np.ndarray
    extra_inputs: Dict[str, np.ndarray] = field(default_factory=dict)


class PagedLanguageModel:
    """A compiled paged language model and its caches, driven one sequence at a time.

    ``forward`` appends ``T`` new tokens after ``past_len`` cached ones and returns the logits of the last
    ``num_sampled`` of them. ``past_len=0`` starts a new sequence in the same cache.

    :param budget: The KV cache reservation (``kv_cache.plan_kv_blocks``): fixed blocks reserved now, or a dynamic
        cache sized per request with ``reserve`` and freed with ``clear``.
    :param available_memory: Bytes the device can give the caches, given the number of cache tensors; defaults to
        GenAI's measure for the device (tests pass their own).
    """

    def __init__(
        self,
        model: ov.Model,
        core: ov.Core,
        device: str = "CPU",
        properties: Optional[Mapping] = None,
        budget: CacheBudget = CacheBudget(),
        available_memory: Optional[Callable[[int], int]] = None,
    ):
        prepare_model_for_paged_attention(model)
        self.compiled = core.compile_model(model, device, dict(properties or {}))
        self.request = self.compiled.create_infer_request()
        devices = list(self.compiled.get_property("EXECUTION_DEVICES"))
        self.is_gpu = bool(devices) and all("GPU" in d for d in devices)
        context = self.compiled.get_context() if self.is_gpu else None
        self.budget = budget

        self.input_names: set[str] = set()
        self._ports: Dict[str, ov.Output] = {}
        la_prefixes: list[str] = []
        for port in self.compiled.inputs:
            names = port.get_names()
            self.input_names |= names
            for name in names:
                self._ports[name] = port
                if name.endswith(_LA_GROUP_SUFFIX) and name != _LA_GROUP_SUFFIX:
                    la_prefixes.append(name[: -len(_LA_GROUP_SUFFIX)])
        self._la_groups = [_LinearAttentionGroup(prefix) for prefix in sorted(set(la_prefixes))]
        la_inputs = {g.prefix + s for g in self._la_groups for s in ("block_indices", "block_indices_begins", "past_lens", "cache_interval")}
        # A port is model-specific only if none of its names is one this runtime fills: PA ports can carry
        # several aliases (LFM3's positions are ``position_ids`` and ``query_positions``).
        self.extra_input_names = set()
        for port in self.compiled.inputs:
            names = port.get_names()
            if any(n in _CORE_INPUTS or n in la_inputs or BLOCK_CACHE_RE.match(n) or LA_TABLE_RE.match(n) for n in names):
                continue
            named = sorted(n for n in names if not n.isdigit())
            if named:
                self.extra_input_names.add(named[0])

        self.layout = CacheLayout.from_ports(list(self.compiled.inputs), self.is_gpu)
        self.block_size = self.layout.block_size
        if available_memory is None:
            if self.is_gpu:
                execution_device = devices[0]
                available_memory = lambda tensors: gpu_available_memory(core, execution_device, tensors)  # noqa: E731
            else:
                available_memory = lambda tensors: cpu_available_memory()  # noqa: E731
        tensors = self.layout.num_cache_tensors
        fixed_blocks = plan_kv_blocks(self.layout, budget, available_memory(tensors)) if budget.fixed else None
        # GenAI caps dynamic growth by free memory on GPU only.
        spare = (lambda: available_memory(tensors)) if self.is_gpu and fixed_blocks is None else None
        self.cache = PagedCache(self.layout, self.request, context, fixed_blocks, spare)
        if fixed_blocks is not None:
            logger.info(
                "Reserved %d KV blocks of %d tokens (%d bytes)", fixed_blocks, self.block_size, self.cache.allocated_bytes
            )

        self._buffers: Dict[str, np.ndarray] = {}
        logits = next(o for o in self.compiled.outputs if "logits" in o.get_names())
        self._logits_port = logits
        self.vocab_size = logits.get_partial_shape()[-1].get_length()
        position_port = self._ports.get("position_ids")
        self.position_rank = position_port.get_partial_shape().rank.get_length() if position_port is not None else 0

    # --------------------------------------------------------------------------------------------- caches
    @property
    def num_blocks(self) -> int:
        return self.cache.num_blocks

    def reserve(self, tokens: int) -> None:
        """Room for a request of ``tokens`` cached tokens, in one allocation (no-op for a fixed reservation that
        holds it; ``CacheCapacityError`` if it does not)."""
        self.cache.reserve(tokens)

    def clear(self) -> None:
        """Free a dynamic cache between requests (a fixed reservation stays)."""
        self.cache.clear()

    # --------------------------------------------------------------------------------------------- inputs
    def _set(self, name: str, value: np.ndarray) -> None:
        """Copy into a persistent host buffer bound to the request; rebind only when the shape changes."""
        port = self._ports[name]
        key = port.get_any_name()
        buffer = self._buffers.get(key)
        if buffer is None or buffer.shape != value.shape or buffer.dtype != value.dtype:
            buffer = np.array(value, copy=True, order="C")
            self._buffers[key] = buffer
            self.request.set_tensor(port, ov.Tensor(buffer, shared_memory=True))
        else:
            np.copyto(buffer, value, casting="unsafe")

    def _element_dtype(self, name: str) -> np.dtype:
        return self._ports[name].get_element_type().to_dtype()

    def forward(self, step: PagedStep, past_len: int, num_sampled: int = 1) -> np.ndarray:
        """Run ``T = len(step.inputs_embeds)`` new tokens; returns float32 logits [num_sampled, vocab]."""
        tokens = int(step.inputs_embeds.shape[0])
        if tokens == 0:
            raise ValueError("forward() needs at least one token")
        total = past_len + tokens
        self.cache.grow_for(total)
        num_blocks = math.ceil(total / self.block_size)

        self._set("inputs_embeds", np.ascontiguousarray(step.inputs_embeds, dtype=np.float32))
        if "position_ids" in self._ports:
            position_ids = np.asarray(step.position_ids, dtype=np.int64)
            if self.position_rank == 1:
                position_ids = position_ids.reshape(-1) if position_ids.ndim == 1 else position_ids[0]
            elif position_ids.ndim == 1:
                position_ids = np.broadcast_to(position_ids, (self._ports["position_ids"].get_partial_shape()[0].get_length(), tokens))
            self._set("position_ids", np.ascontiguousarray(position_ids))

        missing = {n for n in self.extra_input_names if not (self._ports[n].get_names() & set(step.extra_inputs))}
        if missing:
            raise ValueError(f"The language model needs inputs {sorted(missing)}")
        for name, value in step.extra_inputs.items():
            if name not in self._ports:
                continue
            self._set(name, np.ascontiguousarray(value, dtype=self._element_dtype(name)))

        self._set("past_lens", np.array([past_len], dtype=np.int32))
        self._set("subsequence_begins", np.array([0, tokens], dtype=np.int32))
        self._set("block_indices", np.arange(num_blocks, dtype=np.int32))
        self._set("block_indices_begins", np.array([0, num_blocks], dtype=np.int32))
        self._set("max_context_len", np.array(total, dtype=np.int32))
        if "score_aggregation_window" in self._ports:
            # No cache eviction: GenAI leaves the window unset; an empty tensor disables score aggregation.
            self._set("score_aggregation_window", np.zeros([0], dtype=np.int32))
        if self._la_groups:
            if past_len == 0:
                self.cache.zero_tables()
            for group in self._la_groups:
                self._set(group.prefix + "block_indices", np.array([0, 0], dtype=np.int32))
                self._set(group.prefix + "block_indices_begins", np.array([0, 2], dtype=np.int32))
                self._set(group.prefix + "past_lens", np.array([past_len], dtype=np.int32))
                self._set(group.prefix + "cache_interval", np.array([0], dtype=np.int32))
        if "sampled_tokens_indices" in self._ports:
            num_sampled = max(1, min(num_sampled, tokens))
            self._set("sampled_tokens_indices", np.arange(tokens - num_sampled, tokens, dtype=np.int64))
        self.request.infer()
        logits = self.request.get_tensor(self._logits_port).data
        return np.array(logits.reshape(-1, self.vocab_size)[-num_sampled:], dtype=np.float32)

    def release(self) -> None:
        self.cache.release()
        self._buffers.clear()
        self.request = None
        self.compiled = None
