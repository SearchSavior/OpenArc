"""Qwen4-MoE written directly with the OpenVINO Python opset, from the Hugging Face checkpoint.

Every block is emitted in the exact operation form that OpenVINO's transformations recognise, the same form the
optimum-intel export produces, so ``paged_attention_transformation`` and the CPU/GPU plugin fusions pick the same
kernels:

* GatedDeltaNet: a ``Loop`` whose body is the recurrent gated delta rule step, plus l2-normalised q/k and the
  grouped-query ``Gather`` before it (GatedDeltaNetFusion -> PagedGatedDeltaNet), the depthwise causal
  ``GroupConvolution`` over ``Concat(conv_state, x)`` (PagedCausalConv1D), and the gated RMS norm.
* Indexed attention: ``QSAPrepare`` / ``SparseAttentionIndexer`` / ``SparseAttention`` over ``Concat(past, new)``
  key/value states (PagedQSAIndexer, PagedSparseAttention), partial interleaved M-RoPE as ``VariadicSplit`` RoPE.
* MoE: the batched ``Tile -> MatMul`` experts with a ``ScatterElementsUpdate`` routing matrix (MoE fusion), and a
  sigmoid-gated shared expert.
* Hyper-connections: grouped RMS norm, low-rank sigmoid mixing and 2*sigmoid block injection (GatedResidual fusion).
* PLE: n-gram embedding gating and the dilated causal conv over a ``ReadValue`` history.

States are ``ReadValue(Broadcast(0, [batch, ...])) -> Gather(beam_idx)`` / ``Assign`` pairs named like the optimum
export (``cache_params.past.<kind>.<n>``), which ``paged_attention_transformation`` turns into paged cache inputs.

Weights become f16 constants followed by ``Convert`` to f32 (the decompression form the plugins keep compressed);
``compress_model_transformation`` then gives the remaining float constants the same precision as a saved IR.
"""

from __future__ import annotations

import math
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import openvino as ov
import openvino.opset1 as op1
import openvino.opset13 as ops
import openvino.opset17 as op17
from openvino import Output
from openvino.op.util import Variable, VariableInfo
from openvino.utils.node_factory import NodeFactory

from .weights import ModelConfig, SafetensorsCheckpoint, TextConfig, VisionConfig

INT64_MAX = np.iinfo(np.int64).max
F16_MAX = float(np.finfo(np.float16).max)

Node = Output
_FACTORY = NodeFactory("opset4")


def _i64(values) -> Output:
    return ops.constant(np.asarray(values, dtype=np.int64)).output(0)


def _i32(values) -> Output:
    return ops.constant(np.asarray(values, dtype=np.int32)).output(0)


def _f32(values) -> Output:
    return ops.constant(np.asarray(values, dtype=np.float32)).output(0)


def _scalar_like_rank(value: float, rank: int) -> Output:
    """A float constant of shape [1] * rank, the form a traced PyTorch scalar takes."""
    return _f32(np.full([1] * rank, value, dtype=np.float32))


def _swish(x) -> Output:
    """Single-input Swish (x * sigmoid(x)), the form of a traced SiLU; opset helpers add an explicit beta."""
    return _FACTORY.create("Swish", [_out(x)], {}).output(0)


def _out(node) -> Output:
    return node if isinstance(node, Output) else node.output(0)


class WeightSource:
    """Turns checkpoint tensors into f16 constants + Convert (or f32 constants when asked)."""

    def __init__(self, checkpoint: SafetensorsCheckpoint, keep_f32: bool = False):
        self.checkpoint = checkpoint
        self.keep_f32 = keep_f32

    def has(self, name: str) -> bool:
        return name in self.checkpoint

    def array(self, name: str) -> np.ndarray:
        return self.checkpoint.get_f32(name)

    def constant(self, value: np.ndarray, name: str = "") -> Output:
        """A weight as the compressed IR holds it: an f16 Constant and a Convert to f32 marked as decompression.

        The f32 constant goes through the same FP16 compression pass as a saved IR, one weight at a time, so the
        plugins see the decompression marking (and keep MoE / MLP / FC weights in f16) exactly as for an
        exported model, without a full f32 copy of the checkpoint in memory.
        """
        from openvino._offline_transformations import compress_model_transformation

        node = ops.constant(np.ascontiguousarray(value, dtype=np.float32))
        if name:
            node.set_friendly_name(name)
        if self.keep_f32:
            return node.output(0)
        holder = ov.Model([ops.result(node)], [], "weight")
        compress_model_transformation(holder)
        return holder.get_results()[0].input_value(0)

    def weight(self, name: str, transform: Optional[Callable[[np.ndarray], np.ndarray]] = None) -> Output:
        value = self.array(name)
        if transform is not None:
            value = transform(value)
        return self.constant(value, name)


class _Builder:
    """Shared helpers for all Qwen4-MoE graphs."""

    def __init__(self, weights: WeightSource):
        self.w = weights

    # ---------------------------------------------------------------- primitives
    def linear(self, x: Output, name: str, bias: Optional[str] = None) -> Output:
        out = ops.matmul(x, self.w.weight(name), transpose_a=False, transpose_b=True).output(0)
        if bias is not None and self.w.has(bias):
            out = ops.add(out, self.w.weight(bias)).output(0)
        return out

    def linear_value(self, x: Output, value: np.ndarray, name: str = "") -> Output:
        return ops.matmul(x, self.w.constant(value, name), transpose_a=False, transpose_b=True).output(0)

    @staticmethod
    def rms(x: Output, rank: int, eps: float) -> Output:
        """x / sqrt(mean(x^2) + eps), in the Power/ReduceMean/Add/Sqrt/Divide form of RMSFusion."""
        squared = ops.power(x, _scalar_like_rank(2.0, rank))
        variance = ops.reduce_mean(squared, _i64([-1]), keep_dims=True)
        denom = ops.sqrt(ops.add(variance, _scalar_like_rank(eps, rank)))
        inv = ops.divide(_scalar_like_rank(1.0, rank), denom)
        return ops.multiply(x, inv).output(0)

    def rms_norm(self, x: Output, weight_name: Optional[str], rank: int, eps: float, group: Optional[int] = None) -> Output:
        """Qwen4MoeTextRMSNorm: normalise (per group of ``group`` channels) and scale by (1 + weight)."""
        if group is not None:
            x = ops.reshape(x, _i64([0, 0, -1, group]), special_zero=True).output(0)
            normed = self.rms(x, rank + 1, eps)
            normed = ops.reshape(normed, _i64([0, 0, -1]), special_zero=True).output(0)
        else:
            normed = self.rms(x, rank, eps)
        if weight_name is None:
            return normed
        gamma = 1.0 + self.w.array(weight_name)
        gamma = gamma.reshape([1] * (rank - 1) + [-1])
        return ops.multiply(normed, self.w.constant(gamma, weight_name)).output(0)

    @staticmethod
    def layer_norm(x: Output, gamma: Output, beta: Optional[Output], eps: float = 1e-6) -> Output:
        mvn = ops.mvn(x, _i64([-1]), normalize_variance=True, eps=eps, eps_mode="inside_sqrt")
        out = ops.multiply(mvn, gamma).output(0)
        if beta is not None:
            out = ops.add(out, beta).output(0)
        return out

    @staticmethod
    def shape_dim(x: Output, index: int, output_type=ov.Type.i64) -> Output:
        """[1]-shaped dimension of x."""
        return ops.gather(ops.shape_of(x, output_type), _i64([index]), _i64(0)).output(0)

    @staticmethod
    def neg_tail_slice(x: Output, length: Output, axis: int) -> Output:
        """x[..., -length:] along axis, with length a [1]-shaped i64."""
        start = ops.multiply(length, ops.reshape(_i64(-1), _i64([-1]), special_zero=False))
        return ops.slice(x, start, _i64([INT64_MAX]), _i64([1]), _i64([axis])).output(0)


class _StateSet:
    """ReadValue/Assign pairs; the Assigns become the model's sinks."""

    def __init__(self, batch: Output, beam_idx: Output):
        self.batch = batch
        self.beam_idx = beam_idx
        self.assigns: List = []

    def read(self, name: str, dims: Sequence[int], shape: Sequence[int]) -> Tuple[Variable, Output]:
        """A state [batch, *dims] initialised to zeros, reordered by beam_idx."""
        var_id = f"cache_params.past.{name}cache_params.present.{name}"
        info = VariableInfo()
        info.data_shape = ov.PartialShape(list(shape))
        info.data_type = ov.Type.f32
        info.variable_id = var_id
        variable = Variable(info)
        init_shape = ops.concat([self.batch, _i64(list(dims))], axis=0)
        init = ops.broadcast(_f32(0.0), init_shape)
        read_value = ov.op.read_value(init, variable)
        reordered = ops.gather(read_value, self.beam_idx, _i64(0))
        return variable, reordered.output(0)

    def write(self, value: Output, variable: Variable) -> None:
        # the Python Assign constructor takes a Node (its output 0): build it on a placeholder, then rewire
        placeholder = ops.parameter(variable.get_info().data_shape, ov.Type.f32)
        assign = ov.op.assign(placeholder, variable)
        assign.set_argument(0, value)
        assign.validate_and_infer_types()
        self.assigns.append(assign)


class LanguageModelBuilder(_Builder):
    """The stateful text decoder: inputs_embeds, attention_mask, position_ids, ngram_embeddings, beam_idx -> logits."""

    def __init__(self, config: ModelConfig, weights: WeightSource, prefix: str = "model.language_model."):
        super().__init__(weights)
        self.cfg: TextConfig = config.text
        self.prefix = prefix

    # ---------------------------------------------------------------- blocks
    def hyper_connection(self, x: Output, name: str, combine: bool = True):
        """Qwen4MoeTextGatedResidual: (mixed input, injection weights or None)."""
        c = self.cfg
        hc, h = c.hc_count, c.hidden_size
        normed = self.rms_norm(x, f"{name}.hc_norm.weight", 3, c.rms_norm_eps, group=h)
        down = self.linear(normed, f"{name}.input_mix_weight_down.weight")
        down = _swish(ops.divide(down, self.w.constant(np.full([1, 1, 1], hc, np.float32))))
        mix = ops.sigmoid(self.linear(down, f"{name}.input_mix_weight_up.weight"))
        mix = ops.reshape(mix, _i64([0, 0, hc, h]), special_zero=True)
        streams = ops.reshape(normed, _i64([0, 0, hc, h]), special_zero=True)
        mixed = ops.reduce_mean(ops.multiply(mix, streams), _i64([-2]), keep_dims=False).output(0)
        if not combine:
            return mixed, None
        inject = self.linear(normed, f"{name}.block_inject_weight.weight")
        inject = ops.sigmoid(ops.divide(inject, self.w.constant(np.full([1, 1, 1], hc, np.float32))))
        inject = ops.multiply(inject, self.w.constant(np.full([1, 1, 1], 2.0, np.float32)))
        return mixed, ops.unsqueeze(inject, _i64(-1)).output(0)

    def inject(self, residual: Output, out: Output, weights: Output) -> Output:
        c = self.cfg
        injected = ops.multiply(ops.unsqueeze(out, _i64(-2)), weights)
        injected = ops.reshape(injected, _i64([0, 0, c.hc_count * c.hidden_size]), special_zero=True)
        return ops.add(residual, injected).output(0)

    def padding_mask(self, attention_mask: Output, seq_len: Output) -> Output:
        """attention_mask[:, -seq_len:, None] as f32 (EliminateConvPaddingMaskGating removes it after PA)."""
        mask = self.neg_tail_slice(attention_mask, seq_len, axis=1)
        return ops.convert(ops.unsqueeze(mask, _i64(2)), ov.Type.f32).output(0)

    def gated_delta_net(self, x: Output, name: str, index: int, mask: Output, states: _StateSet) -> Output:
        c = self.cfg
        nk, nv = c.linear_num_key_heads, c.linear_num_value_heads
        dk, dv = c.linear_key_head_dim, c.linear_value_head_dim
        key_dim, value_dim = nk * dk, nv * dv
        conv_dim = 2 * key_dim + value_dim
        kernel = c.linear_conv_kernel_dim

        x = ops.multiply(x, mask).output(0)

        conv_var, conv_state = states.read(f"conv.{index}", [conv_dim, kernel], [-1, conv_dim, kernel])
        qkv = ops.transpose(self.linear(x, f"{name}.in_proj_qkv.weight"), _i64([0, 2, 1])).output(0)
        conv_in = ops.concat([conv_state, qkv], axis=-1).output(0)
        conv_w = self.w.weight(f"{name}.conv1d.weight", lambda a: a.reshape(conv_dim, 1, 1, kernel))
        conv = ops.group_convolution(conv_in, conv_w, [1], [0], [0], [1]).output(0)
        conv = self.neg_tail_slice(conv, self.shape_dim(qkv, 2), axis=2)
        mixed = ops.transpose(_swish(conv), _i64([0, 2, 1]))
        q, k, v = ops.variadic_split(mixed, _i64(-1), _i64([key_dim, key_dim, value_dim])).outputs()

        # q, k: [b, s, nk, dk] -> repeat_interleave to nv heads -> l2norm -> [b, nv, s, dk]
        q4 = ops.reshape(q, _i64([0, 0, -1, dk]), special_zero=True).output(0)
        trip_count = ops.convert(ops.gather(ops.shape_of(q4), _i64(1), _i64(0)), ov.Type.i32).output(0)
        repeat_index = None
        if nv != nk:
            heads = ops.gather(ops.shape_of(q4, ov.Type.i32), _i32(2), _i64(0))
            heads_range = ops.range(_i32(0), heads, _i32(1), ov.Type.i32)
            tiled = ops.tile(ops.unsqueeze(heads_range, _i64(0)), _i64([nv // nk, 1]))
            repeat_index = ops.reshape(ops.transpose(tiled, _i64([1, 0])), _i64([-1]), special_zero=False).output(0)

        def l2norm_heads(t4: Output) -> Output:
            if repeat_index is not None:
                t4 = ops.gather(t4, repeat_index, _i64(2)).output(0)
            square_sum = ops.reduce_sum(ops.multiply(t4, t4), _i64([-1]), keep_dims=True)
            inv = ops.divide(_scalar_like_rank(1.0, 4), ops.sqrt(ops.add(square_sum, _scalar_like_rank(1e-6, 4))))
            return ops.transpose(ops.multiply(t4, inv), _i64([0, 2, 1, 3])).output(0)

        query = l2norm_heads(q4)
        head_size = ops.convert(ops.gather(ops.shape_of(query), _i64(3), _i64(0)), ov.Type.f32)
        query = ops.divide(query, ops.power(head_size, _f32(0.5))).output(0)
        key = l2norm_heads(ops.reshape(k, _i64([0, 0, -1, dk]), special_zero=True).output(0))
        value = ops.transpose(ops.reshape(v, _i64([0, 0, -1, dv]), special_zero=True), _i64([0, 2, 1, 3])).output(0)

        neg_a = -np.exp(self.w.array(f"{name}.A_log"))
        dt_bias = self.w.array(f"{name}.dt_bias").reshape(1, 1, -1)
        a = ops.add(self.linear(x, f"{name}.in_proj_a.weight"), self.w.constant(dt_bias))
        g = ops.multiply(self.w.constant(neg_a), ops.softplus(a))
        g = ops.transpose(g, _i64([0, 2, 1])).output(0)
        beta = ops.transpose(ops.sigmoid(self.linear(x, f"{name}.in_proj_b.weight")), _i64([0, 2, 1])).output(0)

        ssm_var, ssm_state = states.read(f"ssm.{index}", [nv, dk, dv], [-1, nv, dk, dv])
        out_init = ops.broadcast(_f32(0.0), ops.shape_of(value)).output(0)
        core, last_state = self._delta_rule_loop(trip_count, query, key, value, g, beta, ssm_state, out_init)

        flat = ops.concat(
            [ops.reshape(core, _i64([-1]), special_zero=False), ops.reshape(last_state, _i64([-1]), special_zero=False)],
            axis=0,
        )
        value_shape = ops.shape_of(value)
        split_at = ops.reduce_prod(value_shape, _i64([0]), keep_dims=True)
        core = ops.reshape(ops.slice(flat, _i64([0]), split_at, _i64([1]), _i64([0])), value_shape, special_zero=False)
        new_state = ops.slice(flat, split_at, _i64([INT64_MAX]), _i64([1]), _i64([0]))
        states.write(ops.reshape(new_state, ops.shape_of(ssm_state), special_zero=False).output(0), ssm_var)
        states.write(self.neg_tail_slice(conv_in, self.shape_dim(conv_state, 2), axis=2), conv_var)

        core = ops.reshape(ops.transpose(core, _i64([0, 2, 1, 3])), _i64([-1, dv]), special_zero=False).output(0)
        # Qwen4MoeTextRMSNormGated: weight * norm(x) * act(z)
        normed = self.rms(core, 2, c.rms_norm_eps)
        norm_w = self.w.array(f"{name}.norm.weight").reshape(1, -1)
        normed = ops.multiply(self.w.constant(norm_w, f"{name}.norm.weight"), normed).output(0)
        z = ops.reshape(self.linear(x, f"{name}.in_proj_z.weight"), _i64([0, 0, nv, dv]), special_zero=True)
        z = ops.reshape(z, _i64([-1, dv]), special_zero=False)
        gate = ops.sigmoid(z) if c.output_gate_type == "sigmoid" else _swish(z)
        gated = ops.multiply(normed, gate)
        out_shape = ops.concat([ops.gather(ops.shape_of(x), _i64([0, 1]), _i64(0)), _i64([-1])], axis=0)
        return self.linear(ops.reshape(gated, out_shape, special_zero=False).output(0), f"{name}.out_proj.weight")

    @staticmethod
    def _delta_rule_loop(trip_count, query, key, value, g, beta, state, out_init) -> Tuple[Output, Output]:
        """The recurrent gated delta rule as the Loop matched by GatedDeltaNetFusion."""
        q_shape = query.get_partial_shape()
        heads, dk = q_shape[1], q_shape[3]
        dv = value.get_partial_shape()[3]
        p_iter = ops.parameter([], ov.Type.i32, name="iteration")
        p_q = ops.parameter([-1, heads, 1, dk], ov.Type.f32)
        p_k = ops.parameter([-1, heads, 1, dk], ov.Type.f32)
        p_v = ops.parameter([-1, heads, 1, dv], ov.Type.f32)
        p_g = ops.parameter([-1, heads, 1], ov.Type.f32)
        p_beta = ops.parameter([-1, heads, 1], ov.Type.f32)
        p_state = ops.parameter([-1, heads, dk, dv], ov.Type.f32)
        p_out = ops.parameter([-1, heads, -1, dv], ov.Type.f32)

        decay = ops.unsqueeze(ops.exp(p_g), _i64(-1))
        gated_state = ops.multiply(p_state, decay)
        k_col = ops.unsqueeze(op1.squeeze(p_k, _i64(2)), _i64(-1))
        v_t = op1.squeeze(p_v, _i64(2))
        kv_mem = ops.reduce_sum(ops.multiply(gated_state, k_col), _i64(-2), keep_dims=False)
        delta = ops.multiply(ops.subtract(v_t, kv_mem), p_beta)
        new_state = ops.add(gated_state, ops.multiply(k_col, ops.unsqueeze(delta, _i64(-2))))
        q_col = ops.unsqueeze(op1.squeeze(p_q, _i64(2)), _i64(-1))
        out_t = ops.reduce_sum(ops.multiply(new_state, q_col), _i64(-2), keep_dims=True)
        new_out = ops.scatter_update(p_out, ops.unsqueeze(p_iter, _i64(0)), out_t, _i64(2))

        r_cond = ops.result(ops.constant(np.array([True])))
        r_state = ops.result(new_state)
        r_out = ops.result(new_out)
        body = ov.Model(
            [r_cond, r_state, r_out], [p_iter, p_q, p_k, p_v, p_g, p_beta, p_state, p_out], "gated_delta_rule_step"
        )

        loop = ov.op.loop(trip_count, ops.constant(np.array(True)).output(0))
        loop.set_function(body)
        loop.set_special_body_ports([0, 0])
        for param, value_in in ((p_q, query), (p_k, key), (p_v, value), (p_g, g), (p_beta, beta)):
            loop.set_sliced_input(param, value_in, 0, 1, 1, -1, 2)
        loop.set_merged_input(p_state, state, new_state.output(0))
        loop.set_merged_input(p_out, out_init, new_out.output(0))
        out = loop.get_iter_value(new_out.output(0), -1)
        last_state = loop.get_iter_value(new_state.output(0), -1)
        loop.validate_and_infer_types()
        return out, last_state

    # ---------------------------------------------------------------- rope / attention
    def mrope_cos_sin(self, position_ids: Output) -> Tuple[Output, Output]:
        """Interleaved M-RoPE cos/sin [b, s, rotary_dim] from position_ids[1:] (t, h, w)."""
        c = self.cfg
        rot = c.rotary_dim
        inv_freq = 1.0 / (c.rope_theta ** (np.arange(0, rot, 2, dtype=np.float32) / rot))
        axis = np.zeros(inv_freq.shape[0], dtype=np.int64)
        for dim, offset in ((1, 1), (2, 2)):
            axis[offset : c.mrope_section[dim] * 3 : 3] = dim
        axis_freq = (np.eye(3, dtype=np.float32)[:, axis] * inv_freq).reshape(1, 1, 3, -1)  # [1, 1, 3, rot/2]
        thw = ops.slice(position_ids, _i64([1]), _i64([INT64_MAX]), _i64([1]), _i64([0]))
        thw = ops.transpose(ops.convert(thw, ov.Type.f32), _i64([1, 2, 0]))
        freqs = ops.reduce_sum(ops.multiply(ops.unsqueeze(thw, _i64(-1)), _f32(axis_freq)), _i64([-2]), keep_dims=False)
        emb = ops.concat([freqs, freqs], axis=-1)
        return ops.cos(emb).output(0), ops.sin(emb).output(0)

    @staticmethod
    def apply_rope(x: Output, cos_u: Output, sin_u: Output, rotary_dim: int, head_dim: int) -> Output:
        """VariadicSplit form of rotate-half RoPE on [b, h, s, d] (partial rotation keeps the tail)."""
        full = rotary_dim == head_dim
        if full:
            x_rope, x_pass = x, None
        else:
            x_rope, x_pass = ops.variadic_split(x, _i64(3), _i64([rotary_dim, head_dim - rotary_dim])).outputs()
        x1, x2 = ops.variadic_split(x_rope, _i64(3), _i64([rotary_dim // 2, rotary_dim // 2])).outputs()
        rotated = ops.concat([ops.multiply(x2, _f32(-1.0)), x1], axis=-1)
        out = ops.add(ops.multiply(x_rope, cos_u), ops.multiply(rotated, sin_u)).output(0)
        return out if full else ops.concat([out, x_pass], axis=-1).output(0)

    def indexed_attention(
        self, x: Output, name: str, index: int, cos: Output, sin: Output, cos_u: Output, sin_u: Output,
        key_length: Output, states: _StateSet,
    ) -> Output:
        c = self.cfg
        nh, nkv, hd, rot = c.num_attention_heads, c.num_key_value_heads, c.head_dim, c.rotary_dim

        v_var, v_past = states.read(f"value.{index}", [nkv, 0, hd], [-1, nkv, -1, hd])
        value = ops.transpose(
            ops.reshape(self.linear(x, f"{name}.v_proj.weight"), _i64([0, 0, nkv, hd]), special_zero=True),
            _i64([0, 2, 1, 3]),
        )
        value = ops.concat([v_past, value], axis=2).output(0)
        states.write(value, v_var)

        k_var, k_past = states.read(f"key.{index}", [nkv, 0, hd], [-1, nkv, -1, hd])
        key = ops.reshape(self.linear(x, f"{name}.k_proj.weight"), _i64([0, 0, nkv, hd]), special_zero=True).output(0)
        key = ops.transpose(self.rms_norm(key, f"{name}.k_norm.weight", 4, c.rms_norm_eps), _i64([0, 2, 1, 3])).output(0)
        key = self.apply_rope(key, cos_u, sin_u, rot, hd)
        key = ops.concat([k_past, key], axis=2).output(0)
        states.write(key, k_var)

        # QSA indexer
        ni, nik, ihd = c.indexer_n_heads, c.indexer_kv_heads, c.indexer_head_dim
        rope_var, rope_past = states.read(f"incomplete_index_rope.{index}", [2 * rot], [-1, 2 * rot])
        qk = self.linear(x, f"{name}.indexer.index_qk_proj.weight")
        index_q, raw_index_k = ops.variadic_split(qk, _i64(-1), _i64([ni * ihd, nik * ihd])).outputs()
        raw_index_k = ops.reshape(raw_index_k, _i64([0, 0, nik * ihd]), special_zero=True).output(0)
        block_var, block_past = states.read(f"block_index_key.{index}", [0, nik * ihd], [-1, -1, nik * ihd])
        k_norm_weight = self.w.constant(1.0 + self.w.array(f"{name}.indexer.k_layernorm.weight"))
        tail_var, tail_past = states.read(
            f"incomplete_index_key.{index}", [c.indexer_compress_ratio - 1, nik * ihd],
            [-1, c.indexer_compress_ratio - 1, nik * ihd],
        )
        prepared = op17.qsa_prepare(
            raw_index_k, block_past, key_length, cos, sin, k_norm_weight, tail_past, rope_past,
            key_block_size=c.indexer_compress_ratio, epsilon=c.rms_norm_eps,
        )
        states.write(prepared.output(2), rope_var)
        states.write(prepared.output(1), tail_var)
        states.write(prepared.output(0), block_var)

        query, gate = ops.variadic_split(
            ops.reshape(self.linear(x, f"{name}.q_proj.weight"), _i64([0, 0, nh, 2 * hd]), special_zero=True),
            _i64(-1), _i64([hd, hd]),
        ).outputs()
        query = ops.reshape(query, _i64([0, 0, nh, hd]), special_zero=True).output(0)
        query = ops.transpose(self.rms_norm(query, f"{name}.q_norm.weight", 4, c.rms_norm_eps), _i64([0, 2, 1, 3])).output(0)
        query = self.apply_rope(query, cos_u, sin_u, rot, hd)

        index_q = ops.reshape(index_q, _i64([0, 0, ni, ihd]), special_zero=True).output(0)
        index_q = ops.transpose(self.rms_norm(index_q, f"{name}.indexer.q_layernorm.weight", 4, c.rms_norm_eps), _i64([0, 2, 1, 3])).output(0)
        index_q = self.apply_rope(index_q, cos_u, sin_u, rot, ihd)
        selected = op17.sparse_attention_indexer(
            index_q, prepared.output(0), key_length,
            key_block_size=c.indexer_compress_ratio, token_budget=c.indexer_budget, num_selection_heads=nik,
        )
        attn = op17.sparse_attention(
            query, key, value, selected.output(0), selected.output(1), key_length,
            key_block_size=c.indexer_compress_ratio, query_block_size=1, causal=True,
        )
        attn = ops.reshape(ops.transpose(attn, _i64([0, 2, 1, 3])), _i64([0, 0, nh * hd]), special_zero=True)
        gate = ops.sigmoid(ops.reshape(gate, _i64([0, 0, nh * hd]), special_zero=True))
        return self.linear(ops.multiply(attn, gate).output(0), f"{name}.o_proj.weight")

    # ---------------------------------------------------------------- MoE
    def expert_weights(self, name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """gate [E, I, H], up [E, I, H], down [E, H, I] from fused or per-expert checkpoint tensors."""
        c = self.cfg
        if self.w.has(f"{name}.experts.gate_up_proj"):
            gate_up = self.w.array(f"{name}.experts.gate_up_proj")
            inter = gate_up.shape[1] // 2
            return gate_up[:, :inter], gate_up[:, inter:], self.w.array(f"{name}.experts.down_proj")
        gate = np.stack([self.w.array(f"{name}.experts.{e}.gate_proj.weight") for e in range(c.num_experts)])
        up = np.stack([self.w.array(f"{name}.experts.{e}.up_proj.weight") for e in range(c.num_experts)])
        down = np.stack([self.w.array(f"{name}.experts.{e}.down_proj.weight") for e in range(c.num_experts)])
        return gate, up, down

    def sparse_moe(self, x: Output, name: str) -> Output:
        c = self.cfg
        h, e, k = c.hidden_size, c.num_experts, c.num_experts_per_tok
        flat = ops.reshape(x, _i64([-1, h]), special_zero=False).output(0)

        gate_w, up_w, down_w = self.expert_weights(name)
        tiled = ops.reshape(ops.tile(flat, _i64([e, 1])), _i64([e, -1, h]), special_zero=False)
        act = _swish(ops.matmul(tiled, self.w.constant(gate_w), False, True))
        up = ops.matmul(tiled, self.w.constant(up_w), False, True)
        experts = ops.matmul(ops.multiply(act, up), self.w.constant(down_w), False, True)
        experts = ops.reshape(experts, _i64([e, 0, h]), special_zero=True)

        probs = ops.softmax(self.linear(flat, f"{name}.gate.weight"), -1)
        topk = ops.topk(probs, _i64(k), -1, "max", "value", ov.Type.i64)
        top_values, top_index = topk.output(0), topk.output(1)
        if c.norm_topk_prob:
            top_values = ops.divide(top_values, ops.reduce_sum(top_values, _i64([-1]), keep_dims=True)).output(0)
        top_index = ops.convert(top_index, ov.Type.i32)
        zeros = ops.broadcast(
            _f32(0.0), ops.concat([self.shape_dim(top_index, 0), _i64([e])], axis=0)
        )
        values = ops.slice(top_values, _i64([0, 0]), ops.shape_of(top_index, ov.Type.i32), _i64([1, 1]), _i64([0, 1]))
        routing = ops.scatter_elements_update(zeros, top_index, values, _i64(1), "none", True)
        routing = ops.unsqueeze(ops.reshape(ops.transpose(routing, _i64([1, 0])), _i64([e, 0]), special_zero=True), _i64(2))
        routed = ops.reduce_sum(ops.multiply(experts, routing), _i64([0]), keep_dims=False)

        shared_gate = ops.sigmoid(self.linear(flat, f"{name}.shared_expert_gate.weight"))
        shared = ops.multiply(
            _swish(self.linear(flat, f"{name}.shared_expert.gate_proj.weight")),
            self.linear(flat, f"{name}.shared_expert.up_proj.weight"),
        )
        shared = self.linear(shared.output(0), f"{name}.shared_expert.down_proj.weight")
        out = ops.add(routed, ops.multiply(shared_gate, shared))
        return ops.reshape(out, ops.shape_of(x), special_zero=False).output(0)

    # ---------------------------------------------------------------- PLE
    def ple(self, hidden: Output, embeddings: Output, name: str, index: int, mask: Output, states: _StateSet) -> Output:
        c = self.cfg
        hc, h = c.hc_count, c.hidden_size
        width = hc * h
        dilation = c.ngram_size
        history = (c.ple_conv_kernel_size - 1) * dilation

        key = self.rms_norm(self.linear(embeddings, f"{name}.key_proj.weight"), f"{name}.norm_key.weight", 3, c.rms_norm_eps, group=h)
        key = ops.reshape(key, _i64([0, 0, hc, h]), special_zero=True)
        query = self.rms_norm(hidden, f"{name}.norm_query.weight", 3, c.rms_norm_eps, group=h)
        query = ops.reshape(query, _i64([0, 0, hc, h]), special_zero=True)
        score = ops.divide(
            ops.reduce_sum(ops.multiply(key, query), _i64([-1]), keep_dims=True), _scalar_like_rank(math.sqrt(h), 4)
        )
        score = ops.multiply(ops.sqrt(ops.maximum(ops.abs(score), _scalar_like_rank(1e-6, 4))), ops.sign(score))
        value = ops.unsqueeze(self.linear(embeddings, f"{name}.value_proj.weight"), _i64(-2))
        gated = ops.reshape(ops.multiply(ops.sigmoid(score), value), _i64([0, 0, width]), special_zero=True).output(0)
        gated_masked = ops.multiply(gated, mask).output(0)
        normed = ops.multiply(self.rms_norm(gated, f"{name}.norm_conv.weight", 3, c.rms_norm_eps, group=h), mask)

        conv_var, conv_state = states.read(f"ple_conv.{index}", [width, history], [-1, width, history])
        conv_in = ops.concat([conv_state, ops.transpose(normed, _i64([0, 2, 1]))], axis=-1).output(0)
        conv_w = self.w.weight(f"{name}.conv1d.weight", lambda a: a.reshape(width, 1, 1, c.ple_conv_kernel_size))
        conv = ops.group_convolution(conv_in, conv_w, [1], [0], [0], [dilation])
        conv = ops.transpose(_swish(conv), _i64([0, 2, 1]))
        states.write(ops.slice(conv_in, _i64([-history]), _i64([INT64_MAX]), _i64([1]), _i64([2])).output(0), conv_var)
        return ops.add(gated_masked, conv).output(0)

    # ---------------------------------------------------------------- model
    def build(self, lm_head: bool = True, hidden_states_output: bool = False) -> ov.Model:
        c = self.cfg
        p = self.prefix
        inputs_embeds = ops.parameter([-1, -1, c.hidden_size], ov.Type.f32, name="inputs_embeds")
        attention_mask = ops.parameter([-1, -1], ov.Type.i64, name="attention_mask")
        position_ids = ops.parameter([4, -1, -1], ov.Type.i64, name="position_ids")
        params = [inputs_embeds, attention_mask, position_ids]
        ngram_embeddings = None
        if c.ple_layers:
            ngram_embeddings = ops.parameter([-1, -1, len(c.ple_layers), c.ple_embed_dim], ov.Type.f32, name="ngram_embeddings")
            params.append(ngram_embeddings)
        beam_idx = ops.parameter([-1], ov.Type.i32, name="beam_idx")
        params.append(beam_idx)
        for param in params:
            param.output(0).get_tensor().set_names({param.get_friendly_name()})

        states = _StateSet(self.shape_dim(inputs_embeds.output(0), 0), beam_idx.output(0))
        seq_len = self.shape_dim(inputs_embeds.output(0), 1)
        mask = self.padding_mask(attention_mask.output(0), seq_len)

        cos = sin = cos_u = sin_u = key_length = None
        if c.attention_layers:
            cos, sin = self.mrope_cos_sin(position_ids.output(0))
            cos_u = ops.unsqueeze(cos, _i64(1)).output(0)
            sin_u = ops.unsqueeze(sin, _i64(1)).output(0)
            key_length = ops.reduce_sum(attention_mask, _i64([-1]), keep_dims=False).output(0)

        hidden = ops.tile(inputs_embeds, _i64([1, 1, c.hc_count])).output(0)
        linear_index = attention_index = ple_index = 0
        for layer in range(c.num_hidden_layers):
            name = f"{p}layers.{layer}"
            if layer in c.ple_layers:
                embeddings = ops.gather(ngram_embeddings, _i64(ple_index), _i64(2)).output(0)
                hidden = ops.add(hidden, self.ple(hidden, embeddings, f"{name}.ple", ple_index, mask, states)).output(0)
                ple_index += 1
            mixed, inject = self.hyper_connection(hidden, f"{name}.attn_hyper_connection")
            if c.layer_types[layer] == "linear_attention":
                out = self.gated_delta_net(mixed, f"{name}.linear_attn", linear_index, mask, states)
                linear_index += 1
            else:
                out = self.indexed_attention(
                    mixed, f"{name}.self_attn", attention_index, cos, sin, cos_u, sin_u, key_length, states
                )
                attention_index += 1
            hidden = self.inject(hidden, out, inject)
            mixed, inject = self.hyper_connection(hidden, f"{name}.mlp_hyper_connection")
            hidden = self.inject(hidden, self.sparse_moe(mixed, f"{name}.mlp"), inject)

        final, _ = self.hyper_connection(hidden, f"{p}hyper_connection_mixer", combine=False)
        results = []
        if lm_head:
            head_name = "lm_head.weight" if self.w.has("lm_head.weight") and not c.tie_word_embeddings else f"{p}embed_tokens.weight"
            logits = self.linear(final, head_name)
            result = ops.result(logits)
            result.output(0).get_tensor().set_names({"logits"})
            results.append(result)
        if hidden_states_output:
            result = ops.result(hidden)
            result.output(0).get_tensor().set_names({"hidden_states"})
            results.append(result)
        model = ov.Model(results, states.assigns, params, "qwen4_moe_language_model")
        # Plugin options the exported IR carries for this model (read by Core.compile_model).
        model.set_rt_info("f16", ["runtime_options", "KV_CACHE_PRECISION"])
        model.set_rt_info("8.0", ["runtime_options", "ACTIVATIONS_SCALE_FACTOR"])
        return model


class EmbeddingsBuilder(_Builder):
    """Token embeddings and the n-gram (PLE) embeddings models."""

    def __init__(self, config: ModelConfig, weights: WeightSource, prefix: str = "model.language_model."):
        super().__init__(weights)
        self.cfg = config.text
        self.prefix = prefix

    def text_embeddings(self) -> ov.Model:
        input_ids = ops.parameter([-1, -1], ov.Type.i64, name="input")
        input_ids.output(0).get_tensor().set_names({"input"})
        table = self.w.weight(f"{self.prefix}embed_tokens.weight")
        embeds = ops.gather(table, ops.convert(input_ids, ov.Type.i32), _i64(0))
        result = ops.result(embeds)
        result.output(0).get_tensor().set_names({"inputs_embeds"})
        return ov.Model([result], [input_ids], "qwen4_moe_text_embeddings")

    # n-gram hashing constants, as Qwen4MoeTextNGramEmbedding computes them
    @staticmethod
    def _splitmix64(value: int) -> int:
        mask = (1 << 64) - 1
        value = (value + 0x9E3779B97F4A7C15) & mask
        value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
        value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
        return (value ^ (value >> 31)) & mask

    def _multipliers(self, ple_index: int) -> List[int]:
        c = self.cfg
        half_bound = max(1, (((1 << 63) - 1) // max(c.vocab_size, 1)) // 2)
        base_seed = c.seed + 10007 * ple_index
        mask = (1 << 64) - 1
        return [
            2 * (self._splitmix64((base_seed + 0x9E3779B97F4A7C15 * (i + 1)) & mask) % half_bound) + 1
            for i in range(c.ngram_size)
        ]

    @staticmethod
    def _is_prime(value: int) -> bool:
        if value < 2:
            return False
        if value % 2 == 0:
            return value == 2
        return all(value % d for d in range(3, math.isqrt(value) + 1, 2))

    def _head_vocab(self, ple_index: int) -> Tuple[List[int], List[int]]:
        c = self.cfg
        heads = (c.ngram_size - 1) * c.heads_per_ngram
        sizes, offsets, total, prime = [], [], 0, c.ngram_vocab_size_base - 1
        # primes after base - 1: the global_head_idx-th one for each head of this layer
        needed = (ple_index + 1) * heads
        primes = []
        while len(primes) < needed:
            prime += 1
            if self._is_prime(prime):
                primes.append(prime)
        for head in range(heads):
            size = primes[ple_index * heads + head]
            sizes.append(size)
            offsets.append(total)
            total += size
        return sizes, offsets

    def _ngram_table(self, name: str) -> np.ndarray:
        if self.w.has(f"{name}.ngram_embedding.weight"):
            return self.w.array(f"{name}.ngram_embedding.weight")
        shards = []
        while self.w.has(f"{name}.ngram_embedding.shard_{len(shards)}.weight"):
            shards.append(self.w.array(f"{name}.ngram_embedding.shard_{len(shards)}.weight"))
        if not shards:
            raise KeyError(f"No n-gram embedding table under {name}")
        return np.concatenate(shards, axis=0)

    def ngram_embeddings(self) -> ov.Model:
        """input_ids [N, L], ngram_history [N, ngram_size - 1] -> ngram_embeddings [N, L, n_ple, dim], new history."""
        c = self.cfg
        context = c.ngram_size - 1
        input_ids = ops.parameter([-1, -1], ov.Type.i64, name="input_ids")
        history = ops.parameter([-1, context], ov.Type.i64, name="ngram_history")
        for param in (input_ids, history):
            param.output(0).get_tensor().set_names({param.get_friendly_name()})
        sequence = ops.concat([history, input_ids], axis=1).output(0)
        new_history = ops.slice(sequence, _i64([-context]), _i64([INT64_MAX]), _i64([1]), _i64([1]))
        length = self.shape_dim(input_ids.output(0), 1)
        shifted = []
        for k in range(context + 1):
            if context - k == 0:
                start, end = _i64([0]), length
            else:
                start, end = _i64([context - k]), ops.add(length, _i64([context - k])).output(0)
            shifted.append(ops.slice(sequence, start, end, _i64([1]), _i64([1])).output(0))
        eos = c.eos_token_id

        tables = []
        for ple_index, layer in enumerate(c.ple_layers):
            name = f"{self.prefix}layers.{layer}.ple.ple_embedding"
            if self.w.has(f"{name}.layer_multipliers"):
                multipliers = [int(v) for v in self.w.checkpoint.get(f"{name}.layer_multipliers").tolist()]
            else:
                multipliers = self._multipliers(ple_index)
            if self.w.has(f"{name}.ngram_heads_vocab_sizes"):
                sizes = [int(v) for v in self.w.checkpoint.get(f"{name}.ngram_heads_vocab_sizes").tolist()]
                offsets = [int(v) for v in self.w.checkpoint.get(f"{name}.ngram_heads_offsets").tolist()]
            else:
                sizes, offsets = self._head_vocab(ple_index)

            back = shifted[:2]
            valid = ops.not_equal(shifted[1], _i64([[eos]]))
            for k in range(2, context + 1):
                eos_fill = ops.broadcast(_i64(eos), ops.shape_of(shifted[k], ov.Type.i32))
                back.append(ops.select(valid, shifted[k], eos_fill).output(0))
                if k < context:
                    valid = ops.logical_and(valid, ops.not_equal(shifted[k], _i64([[eos]])))
            mix = ops.multiply(back[0], _i64([[multipliers[0]]])).output(0)
            rows = []
            for order in range(2, c.ngram_size + 1):
                mix = ops.bitwise_xor(mix, ops.multiply(back[order - 1], _i64([[multipliers[order - 1]]]))).output(0)
                first = (order - 2) * c.heads_per_ngram
                head_sizes = np.array(sizes[first : first + c.heads_per_ngram], dtype=np.int64).reshape(1, 1, -1)
                head_offsets = np.array(offsets[first : first + c.heads_per_ngram], dtype=np.int64).reshape(1, 1, -1)
                rows.append(ops.add(ops.floor_mod(ops.unsqueeze(mix, _i64(-1)), _i64(head_sizes)), _i64(head_offsets)).output(0))
            row_ids = ops.convert(ops.concat(rows, axis=-1), ov.Type.i32)
            table = self.w.constant(self._ngram_table(name), f"{name}.ngram_embedding.weight")
            embedded = ops.gather(table, row_ids, _i64(0))
            tables.append(ops.unsqueeze(ops.reshape(embedded, _i64([0, 0, c.ple_embed_dim]), special_zero=True), _i64(2)).output(0))
        stacked = tables[0] if len(tables) == 1 else ops.concat(tables, axis=2).output(0)
        r_embed = ops.result(stacked)
        r_embed.output(0).get_tensor().set_names({"ngram_embeddings"})
        r_history = ops.result(new_history)
        r_history.output(0).get_tensor().set_names({"new_ngram_history"})
        return ov.Model([r_embed, r_history], [input_ids, history], "qwen4_moe_ngram_embeddings")


class VisionBuilder(_Builder):
    """The vision tower as the three models the VLM pipeline runs.

    * ``vision_embeddings``: hidden_states [N, C*T*P*P] (processor patches) -> [N, hidden] (Conv3d patch embedding).
    * ``vision_embeddings_pos``: input i64 [4, N] (bilinear taps into the learned position table) -> [4, N, hidden];
      the caller adds the tap rows weighted by their interpolation weights to the patch embeddings.
    * ``vision_embeddings_merger``: hidden_states [N, hidden], attention_mask [1, N, N] (0 within a frame, -inf
      across), rotary_pos_emb [N, head_dim / 2] -> [N / merge^2, out_hidden_size] (blocks, final norm, merger).
    """

    def __init__(self, config: ModelConfig, weights: WeightSource, prefix: str = "model.visual."):
        super().__init__(weights)
        if config.vision is None:
            raise ValueError("The checkpoint has no vision tower")
        self.cfg: VisionConfig = config.vision
        self.prefix = prefix

    @staticmethod
    def _named(param):
        param.output(0).get_tensor().set_names({param.get_friendly_name()})
        return param

    @staticmethod
    def _result(value, name: str = "last_hidden_state") -> ov.Node:
        result = ops.result(value)
        result.output(0).get_tensor().set_names({name})
        return result

    def patch_embeddings(self) -> ov.Model:
        v, p = self.cfg, self.prefix
        pixel_values = self._named(ops.parameter([-1, -1], ov.Type.f32, name="hidden_states"))
        patches = ops.reshape(
            pixel_values, _i64([-1, v.in_channels, v.temporal_patch_size, v.patch_size, v.patch_size]), special_zero=False
        )
        kernel = [v.temporal_patch_size, v.patch_size, v.patch_size]
        hidden = ops.convolution(patches, self.w.weight(f"{p}patch_embed.proj.weight"), kernel, [0, 0, 0], [0, 0, 0], [1, 1, 1])
        if self.w.has(f"{p}patch_embed.proj.bias"):
            hidden = ops.add(hidden, self.w.weight(f"{p}patch_embed.proj.bias", lambda a: a.reshape(1, -1, 1, 1, 1)))
        hidden = ops.reshape(hidden, _i64([-1, v.hidden_size]), special_zero=False)
        return ov.Model([self._result(hidden)], [pixel_values], "qwen4_moe_vision_embeddings")

    def position_table(self) -> ov.Model:
        indices = self._named(ops.parameter([4, -1], ov.Type.i64, name="input"))
        taps = ops.gather(self.w.weight(f"{self.prefix}pos_embed.weight"), ops.convert(indices, ov.Type.i32), _i64(0))
        return ov.Model([self._result(taps)], [indices], "qwen4_moe_vision_embeddings_pos")

    def _gelu(self, x: Output) -> Output:
        mode = "tanh" if "tanh" in self.cfg.hidden_act else "erf"
        return ops.gelu(x, mode).output(0)

    def merger(self) -> ov.Model:
        v, p = self.cfg, self.prefix
        d, nh, hd = v.hidden_size, v.num_heads, v.head_dim
        rotary_pos_emb = self._named(ops.parameter([-1, hd // 2], ov.Type.f32, name="rotary_pos_emb"))
        attention_mask = self._named(ops.parameter([1, -1, -1], ov.Type.f32, name="attention_mask"))
        hidden_states = self._named(ops.parameter([-1, d], ov.Type.f32, name="hidden_states"))
        hidden = hidden_states.output(0)

        emb = ops.concat([rotary_pos_emb, rotary_pos_emb], axis=-1)
        cos = ops.unsqueeze(ops.cos(emb), _i64(-2)).output(0)
        sin = ops.unsqueeze(ops.sin(emb), _i64(-2)).output(0)
        half = hd // 2

        def rope(t: Output) -> Output:
            t1 = ops.slice(t, _i64([0]), _i64([half]), _i64([1]), _i64([2]))
            t2 = ops.slice(t, _i64([half]), _i64([INT64_MAX]), _i64([1]), _i64([2]))
            rotated = ops.concat([ops.multiply(t2, _f32(-1.0)), t1], axis=-1)
            return ops.add(ops.multiply(t, cos), ops.multiply(rotated, sin)).output(0)

        def norm(x: Output, name: str) -> Output:
            gamma = self.w.weight(f"{name}.weight", lambda a: a.reshape(1, -1))
            beta = self.w.weight(f"{name}.bias", lambda a: a.reshape(1, -1)) if self.w.has(f"{name}.bias") else None
            return self.layer_norm(x, gamma, beta)

        for block in range(v.depth):
            name = f"{p}blocks.{block}"
            qkv = self.linear(norm(hidden, f"{name}.norm1"), f"{name}.attn.qkv.weight", f"{name}.attn.qkv.bias")
            qkv = ops.transpose(ops.reshape(qkv, _i64([0, 3, nh, hd]), special_zero=True), _i64([1, 0, 2, 3]))
            q, k, val = (op1.squeeze(part, _i64(0)).output(0) for part in ops.split(qkv, _i64(0), 3).outputs())
            q = ops.transpose(rope(q), _i64([1, 0, 2]))
            k = ops.transpose(rope(k), _i64([1, 0, 2]))
            val = ops.transpose(val, _i64([1, 0, 2]))
            attn = ops.scaled_dot_product_attention(q, k, val, attention_mask, causal=False)
            attn = ops.reshape(ops.transpose(attn, _i64([1, 0, 2])), _i64([-1, d]), special_zero=False)
            hidden = ops.add(hidden, self.linear(attn.output(0), f"{name}.attn.proj.weight", f"{name}.attn.proj.bias")).output(0)
            mlp = self.linear(norm(hidden, f"{name}.norm2"), f"{name}.mlp.linear_fc1.weight", f"{name}.mlp.linear_fc1.bias")
            mlp = self.linear(self._gelu(mlp), f"{name}.mlp.linear_fc2.weight", f"{name}.mlp.linear_fc2.bias")
            hidden = ops.add(hidden, mlp).output(0)

        merged = ops.reshape(norm(hidden, f"{p}merger.norm"), _i64([-1, d * v.spatial_merge_size**2]), special_zero=False)
        merged = self.linear(merged.output(0), f"{p}merger.linear_fc1.weight", f"{p}merger.linear_fc1.bias")
        merged = self.linear(ops.gelu(merged, "erf").output(0), f"{p}merger.linear_fc2.weight", f"{p}merger.linear_fc2.bias")
        params = [rotary_pos_emb, attention_mask, hidden_states]
        return ov.Model([self._result(merged)], params, "qwen4_moe_vision_embeddings_merger")

    def build(self) -> Dict[str, ov.Model]:
        return {
            "vision_embeddings": self.patch_embeddings(),
            "vision_embeddings_pos": self.position_table(),
            "vision_embeddings_merger": self.merger(),
        }


def _language_prefix(checkpoint: SafetensorsCheckpoint) -> str:
    for prefix in ("model.language_model.", "model.", "language_model.model.", ""):
        if f"{prefix}embed_tokens.weight" in checkpoint:
            return prefix
    raise KeyError("Cannot find embed_tokens.weight in the checkpoint")


def _vision_prefix(checkpoint: SafetensorsCheckpoint) -> Optional[str]:
    for prefix in ("model.visual.", "visual.", "model.vision_tower."):
        if f"{prefix}patch_embed.proj.weight" in checkpoint:
            return prefix
    return None


def finalize(model: ov.Model) -> ov.Model:
    """FP16 compression of the remaining float constants, as ``ov.save_model`` applies it to an exported IR."""
    from openvino._offline_transformations import compress_model_transformation

    compress_model_transformation(model)
    model.validate_nodes_and_infer_types()
    return model


def build_models(model_dir: str, keep_f32: bool = False, with_vision: bool = True) -> Dict[str, ov.Model]:
    """All Qwen4-MoE models from a Hugging Face checkpoint folder, keyed by role."""
    config = ModelConfig.from_dir(model_dir)
    checkpoint = SafetensorsCheckpoint(model_dir)
    weights = WeightSource(checkpoint, keep_f32=keep_f32)
    text_prefix = _language_prefix(checkpoint)
    models = {
        "language": LanguageModelBuilder(config, weights, text_prefix).build(),
        "text_embeddings": EmbeddingsBuilder(config, weights, text_prefix).text_embeddings(),
    }
    if config.text.ple_layers:
        models["ngram_embeddings"] = EmbeddingsBuilder(config, weights, text_prefix).ngram_embeddings()
    vision_prefix = _vision_prefix(checkpoint)
    if with_vision and config.vision is not None and vision_prefix is not None:
        models.update(VisionBuilder(config, weights, vision_prefix).build())
    if not keep_f32:
        for model in models.values():
            finalize(model)
    return models
