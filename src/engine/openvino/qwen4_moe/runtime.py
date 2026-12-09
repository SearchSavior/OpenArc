"""Paged execution of the Qwen4-MoE language model in plain OpenVINO.

The stateful model from ``graph.py`` goes through the same two rewrites the OpenVINO GenAI continuous-batching
pipeline applies before compiling (``SDPAToPagedAttention`` with score aggregation allowed, then a ``Gather`` of the
sampled tokens in front of the LM head). That is what makes the plugins pick their paged kernels: PagedAttention /
sparse PagedAttention with the QSA indexer for the indexed-attention layers, ``PagedGatedDeltaNet`` and
``PagedCausalConv1D`` for the linear-attention and PLE layers. The cache tensors are then laid out the way the GenAI
cache managers lay them out:

* KV and QSA index caches: the compiled input shape with dim 0 = number of blocks. Blocks hold 32 tokens on CPU,
  16 on GPU (256 when the GPU plugin selected XAttention), and the index key cache must use the same block size.
* Linear-attention tables (conv and gated-delta state): one row per sequence. A sequence reads and writes its own
  row (``la.block_indices = [row, row]``), ``la.past_lens`` is the number of processed tokens and
  ``la.cache_interval`` is 0 (no intermediate snapshots).

On GPU every cache tensor is a remote tensor of the compiled model's context, as in GenAI.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import openvino as ov
from openvino import opset13 as ops

logger = logging.getLogger(__name__)

KV_CACHE_PREFIXES = ("key_cache.", "value_cache.", "index_key_cache.", "index_block_rope_cache.", "block_index_keys_cache.")
LA_CACHE_PREFIXES = ("conv_state_table.", "gated_delta_state_table.")
CPU_BLOCK_SIZE = 32
GPU_BLOCK_SIZE = 16
GPU_XATTENTION_BLOCK_SIZE = 256


def _find_lm_head(model: ov.Model):
    """The LM-head MatMul feeding the ``logits`` output (GenAI ``find_llm_matmul``, Matmul -> Result form)."""
    logits = model.output(0)
    for output in model.outputs:
        if "logits" in output.get_names():
            logits = output
            break
    node = logits.get_node().input_value(0).get_node()
    if node.get_type_name() == "MatMul":
        return node
    if node.get_type_name() in ("Add", "Transpose", "Convert"):
        inner = node.input_value(0).get_node()
        if inner.get_type_name() == "MatMul":
            return inner
    return None


def prepare_model_for_paged_attention(model: ov.Model) -> ov.Model:
    """SDPAToPagedAttention and gather-before-matmul, with the arguments the continuous-batching pipeline uses."""
    from openvino._offline_transformations import paged_attention_transformation

    paged_attention_transformation(
        model,
        False,  # use_block_indices_inputs (per-layer cache control, eviction only)
        False,  # use_score_outputs
        True,  # allow_score_aggregation
        False,  # allow_cache_rotation
        False,  # allow_xattention
        False,  # allow_adaptive_rkv
    )
    model.validate_nodes_and_infer_types()
    matmul = _find_lm_head(model)
    if matmul is not None and matmul.input(0).get_partial_shape().rank.get_length() == 3:
        indices = ops.parameter(ov.PartialShape([-1]), ov.Type.i64, name="sampled_tokens_indices")
        indices.output(0).get_tensor().set_names({"sampled_tokens_indices"})
        gather = ops.gather(matmul.input_value(0), indices, ops.constant(np.array([0], dtype=np.int64)))
        matmul.input(0).replace_source_output(gather.output(0))
        model.add_parameters([indices])
        model.validate_nodes_and_infer_types()
    return model


@dataclass
class StepOutput:
    logits: np.ndarray  # [num_sampled, vocab]


class PagedLanguageModel:
    """A compiled paged language model with its caches, driven one sequence at a time.

    A sequence is identified by its number of processed tokens: ``forward`` appends ``len(inputs_embeds)`` tokens
    after ``past_len`` already cached ones and returns the logits of the last ``num_sampled`` of them. Calling it
    with ``past_len=0`` starts a new sequence in the same cache.
    """

    def __init__(
        self,
        model: ov.Model,
        core: ov.Core,
        device: str = "CPU",
        properties: Optional[Dict] = None,
        initial_tokens: int = 4096,
        max_cache_tokens: Optional[int] = None,
        prepared: bool = False,
        max_cache_bytes: Optional[int] = None,
    ):
        if not prepared:
            prepare_model_for_paged_attention(model)
        self.compiled = core.compile_model(model, device, properties or {})
        self.request = self.compiled.create_infer_request()
        devices = list(self.compiled.get_property("EXECUTION_DEVICES"))
        self.is_gpu = all("GPU" in d for d in devices)
        self._context = self.compiled.get_context() if self.is_gpu else None
        self.max_cache_tokens = max_cache_tokens

        self.input_names = {port.get_any_name() for port in self.compiled.inputs}
        self._cache_ports = {}
        self._la_ports = {}
        for port in self.compiled.inputs:
            name = port.get_any_name()
            if name.startswith(KV_CACHE_PREFIXES):
                self._cache_ports[name] = port
            elif name.startswith(LA_CACHE_PREFIXES):
                self._la_ports[name] = port
        value_caches = [p for n, p in self._cache_ports.items() if n.startswith("value_cache.")]
        if self.is_gpu:
            xattn = value_caches and value_caches[0].get_partial_shape()[2].get_length() == GPU_XATTENTION_BLOCK_SIZE
            self.block_size = GPU_XATTENTION_BLOCK_SIZE if xattn else GPU_BLOCK_SIZE
        else:
            self.block_size = CPU_BLOCK_SIZE
        for name, port in self._cache_ports.items():
            if name.startswith("index_key_cache."):
                dim = port.get_partial_shape()[2]
                if dim.is_static and dim.get_length() != self.block_size:
                    raise RuntimeError(f"{name} holds {dim.get_length()} tokens per block, the KV cache {self.block_size}")

        if max_cache_bytes:
            by_bytes = (max_cache_bytes // max(self.block_bytes(), 1)) * self.block_size
            max_cache_tokens = by_bytes if max_cache_tokens is None else min(max_cache_tokens, by_bytes)
            self.max_cache_tokens = max_cache_tokens
        if self.max_cache_tokens is not None:
            initial_tokens = min(initial_tokens, self.max_cache_tokens)
        self.num_blocks = 0
        self._caches: Dict[str, ov.Tensor] = {}
        self._allocate_blocks(max(1, math.ceil(initial_tokens / self.block_size)))
        self.la_rows = 1
        self._la_tables: Dict[str, ov.Tensor] = {}
        self._la_zero_rows: Dict[str, ov.Tensor] = {}
        for name, port in self._la_ports.items():
            tensor = self._new_tensor(port, self.la_rows)
            self._la_tables[name] = tensor
            self.request.set_tensor(name, tensor)
            zero = ov.Tensor(port.get_element_type(), ov.Shape([1] + list(tensor.get_shape())[1:]))
            zero.data[...] = 0
            self._la_zero_rows[name] = zero

        self._buffers: Dict[str, np.ndarray] = {}
        self.has_ngram = "ngram_embeddings" in self.input_names
        self.has_sampled_indices = "sampled_tokens_indices" in self.input_names
        logits = next(o for o in self.compiled.outputs if "logits" in o.get_names())
        self.vocab_size = logits.get_partial_shape()[-1].get_length()

    # ------------------------------------------------------------------ caches
    def _new_tensor(self, port, rows: int):
        shape = port.get_partial_shape()
        dims = [rows] + [shape[i].get_length() for i in range(1, shape.rank.get_length())]
        if self._context is not None:
            return self._context.create_tensor(port.get_element_type(), ov.Shape(dims), {})
        return ov.Tensor(port.get_element_type(), ov.Shape(dims))

    def _zero_la_row(self, row: int) -> None:
        """A new sequence starts from a zero linear-attention state: the paged kernels read the row even at
        past_len 0, so it is cleared first (GenAI queues the same zeroing for a sequence's first step)."""
        for name, tensor in self._la_tables.items():
            shape = list(tensor.get_shape())
            begin, end = [row] + [0] * (len(shape) - 1), [row + 1] + shape[1:]
            if self._context is not None:
                ov.RemoteTensor(tensor, ov.Coordinate(begin), ov.Coordinate(end)).copy_from(self._la_zero_rows[name])
            else:
                tensor.data[row] = 0

    def _allocate_blocks(self, num_blocks: int) -> None:
        for name, port in self._cache_ports.items():
            tensor = self._new_tensor(port, num_blocks)
            old = self._caches.get(name)
            if old is not None:
                end = list(old.get_shape())
                if self._context is not None:
                    roi = ov.RemoteTensor(tensor, ov.Coordinate([0] * len(end)), ov.Coordinate(end))
                    roi.copy_from(old)
                else:
                    old.copy_to(ov.Tensor(tensor, ov.Coordinate([0] * len(end)), ov.Coordinate(end)))
            self._caches[name] = tensor
            self.request.set_tensor(name, tensor)
        self.num_blocks = num_blocks

    def ensure_capacity(self, total_tokens: int) -> None:
        if self.max_cache_tokens is not None and total_tokens > self.max_cache_tokens:
            raise RuntimeError(f"The sequence needs {total_tokens} cached tokens, the cache is limited to {self.max_cache_tokens}")
        needed = math.ceil(total_tokens / self.block_size)
        if needed > self.num_blocks:
            grown = max(needed, 2 * self.num_blocks)
            if self.max_cache_tokens is not None:
                grown = min(grown, math.ceil(self.max_cache_tokens / self.block_size))
            logger.debug("Growing the KV cache from %d to %d blocks", self.num_blocks, grown)
            self._allocate_blocks(grown)

    def block_bytes(self) -> int:
        """Bytes of one block across all KV and QSA index caches."""
        total = 0
        for port in self._cache_ports.values():
            shape = port.get_partial_shape()
            elements = 1
            for i in range(1, shape.rank.get_length()):
                elements *= shape[i].get_length()
            total += elements * port.get_element_type().size
        return total

    def cache_bytes(self) -> int:
        total = 0
        for tensor in self._caches.values():
            total += tensor.get_byte_size()
        return total

    # ------------------------------------------------------------------ inputs
    def _set(self, name: str, value: np.ndarray) -> None:
        """Copy into a persistent host buffer bound to the request; rebind only when the shape changes."""
        buffer = self._buffers.get(name)
        if buffer is None or buffer.shape != value.shape:
            buffer = np.array(value, copy=True, order="C")
            self._buffers[name] = buffer
            self.request.set_tensor(name, ov.Tensor(buffer, shared_memory=True))
        else:
            np.copyto(buffer, value, casting="unsafe")

    def forward(
        self,
        inputs_embeds: np.ndarray,
        position_ids: np.ndarray,
        past_len: int,
        ngram_embeddings: Optional[np.ndarray] = None,
        num_sampled: int = 1,
    ) -> np.ndarray:
        """Run ``T`` new tokens of one sequence; returns logits [num_sampled, vocab] of its last tokens.

        inputs_embeds: [T, hidden]; position_ids: [4, T] (M-RoPE rows text/t/h/w);
        ngram_embeddings: [T, num_ple_layers, embed_dim].
        """
        tokens = inputs_embeds.shape[0]
        total = past_len + tokens
        self.ensure_capacity(total)
        num_blocks = math.ceil(total / self.block_size)

        self._set("inputs_embeds", inputs_embeds.astype(np.float32, copy=False))
        self._set("position_ids", position_ids.astype(np.int64, copy=False))
        if self.has_ngram:
            if ngram_embeddings is None:
                raise ValueError("The language model needs ngram_embeddings")
            self._set("ngram_embeddings", ngram_embeddings.reshape(tokens, 1, *ngram_embeddings.shape[-2:]))
        self._set("past_lens", np.array([past_len], dtype=np.int32))
        self._set("subsequence_begins", np.array([0, tokens], dtype=np.int32))
        self._set("block_indices", np.arange(num_blocks, dtype=np.int32))
        self._set("block_indices_begins", np.array([0, num_blocks], dtype=np.int32))
        self._set("max_context_len", np.array(total, dtype=np.int32))
        if self._la_ports:
            if past_len == 0:
                self._zero_la_row(0)
            self._set("la.block_indices", np.array([0, 0], dtype=np.int32))
            self._set("la.block_indices_begins", np.array([0, 2], dtype=np.int32))
            self._set("la.past_lens", np.array([past_len], dtype=np.int32))
            self._set("la.cache_interval", np.array([0], dtype=np.int32))
        if self.has_sampled_indices:
            num_sampled = min(num_sampled, tokens)
            self._set("sampled_tokens_indices", np.arange(tokens - num_sampled, tokens, dtype=np.int64))
        self.request.infer()
        logits = self.request.get_tensor("logits").data
        return np.array(logits.reshape(-1, self.vocab_size)[-num_sampled:], dtype=np.float32)

    def release(self) -> None:
        self._caches.clear()
        self._buffers.clear()
        self.request = None
        self.compiled = None
