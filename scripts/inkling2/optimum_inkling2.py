"""optimum-intel support for Inkling 2 (transformers `inkling2_loop`, e.g. thinkingmachines/Inkling-2-Mini).

Importing this module patches optimum-intel in-process so the regular export / runtime entry points work:

    import optimum_inkling2  # noqa: F401  (registers the model)
    from optimum.exporters.openvino import main_export
    main_export("path/to/model", output="out", task="image-text-to-text")

    from optimum.intel import OVModelForVisualCausalLM
    model = OVModelForVisualCausalLM.from_pretrained("out")

What gets registered:
  * export configs for `inkling2_loop` (VLM, image-text-to-text) and `inkling2_loop_text` (language model)
  * a traceable language model forward: KV cache and short-convolution states are flat `cache_params`
    tensors, the looped layers get their own cache slots for every pass, as in transformers
  * a vision patcher: one image per call, the position interpolation taps and rope positions are
    computed on the host with the transformers helpers and passed in as inputs
  * the stateful transformation route (conv states + KV cache -> OpenVINO states)
  * a runtime class for `OVModelForVisualCausalLM`

Exported layout (optimum VLM layout):
  openvino_language_model.xml          inputs_embeds, attention_mask, position_ids, beam_idx -> logits (stateful)
  openvino_text_embeddings_model.xml   input_ids -> inputs_embeds (embedding + embedding RMSNorm)
  openvino_vision_embeddings_model.xml pixel_values, interp_indices, interp_weights, vision_position_ids
                                       -> last_hidden_state (one row per image placeholder token)

Cache layout (`cache_params`, `cache_params.past.*` / `cache_params.present.*`):
  The language model has `num_hidden_layers + (loop_num_passes - 1) * num_loop_layers` cache slots (slot
  `num_hidden_layers + (pass - 1) * num_loop_layers + j` holds pass `pass` of loop layer `loop_start + j`).
  Every slot has 4 short-convolution states (key, value, post-attention, post-mlp) of `conv_kernel_size - 1`
  tokens and a key / value cache. All conv states come first (`conv.{4 * slot + k}`), then key / value pairs
  (`key.{slot}`, `value.{slot}`). Sliding-window layers keep a full KV cache, the window is applied by the mask.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from optimum.exporters.openvino import model_configs as ov_model_configs
from optimum.exporters.openvino import utils as ov_export_utils
from optimum.exporters.openvino.model_configs import (
    BaseVLMOpenVINOConfig,
    TextDecoderWithPositionIdsOpenVINOConfig,
    VLMConfigBehavior,
    get_vlm_text_embeddings_config,
    get_vlm_text_generation_config,
)
from optimum.exporters.openvino.model_patcher import ModelPatcher, OVDecoderModelPatcher, register_ov_batched_mm
from optimum.exporters.tasks import TasksManager
from optimum.utils import DEFAULT_DUMMY_SHAPES
from optimum.utils.input_generators import DummyInputGenerator, DummyTextInputGenerator
from optimum.utils.normalized_config import NormalizedTextConfig, NormalizedVisionConfig

MODEL_TYPE = "inkling2_loop"
TEXT_MODEL_TYPE = "inkling2_loop_text"
# -inf replacement that stays finite in f16 inference
MASK_MIN = float(torch.finfo(torch.float16).min)


# --------------------------------------------------------------------------------------------------------------------
# Cache layout helpers
# --------------------------------------------------------------------------------------------------------------------


def _text_config(config):
    return config.text_config if getattr(config, "text_config", None) is not None else config


def num_cache_slots(config) -> int:
    c = _text_config(config)
    return c.num_hidden_layers + (c.loop_num_passes - 1) * (c.loop_layer_index_end - c.loop_layer_index_start)


def cache_slot_layer(config, slot: int) -> int:
    """Decoder layer index whose attention / convolutions use cache slot `slot`."""
    c = _text_config(config)
    if slot < c.num_hidden_layers:
        return slot
    num_loop_layers = c.loop_layer_index_end - c.loop_layer_index_start
    return c.loop_layer_index_start + (slot - c.num_hidden_layers) % num_loop_layers


def cache_slot_shapes(config, batch_size: int, past_length: int):
    """Shapes of (conv states of the slot) and (key / value of the slot) for every slot."""
    c = _text_config(config)
    width = c.conv_kernel_size - 1
    conv_shapes, kv_shapes = [], []
    for slot in range(num_cache_slots(c)):
        is_sliding = c.layer_types[cache_slot_layer(c, slot)] == "hybrid_sliding"
        kv_heads = c.swa_num_key_value_heads if is_sliding else c.num_key_value_heads
        head_dim = c.swa_head_dim if is_sliding else c.head_dim
        conv_shapes.append(
            [
                (batch_size, kv_heads * head_dim, width),  # key short conv
                (batch_size, kv_heads * head_dim, width),  # value short conv
                (batch_size, c.hidden_size, width),  # post-attention conv
                (batch_size, c.hidden_size, width),  # post-mlp conv
            ]
        )
        kv_shapes.append((batch_size, kv_heads, past_length, head_dim))
    return conv_shapes, kv_shapes


# --------------------------------------------------------------------------------------------------------------------
# Traceable language model forward
# --------------------------------------------------------------------------------------------------------------------
# Mirrors transformers/models/inkling2_loop/modeling_inkling2_loop.py (transformers 5.25) with explicit state tensors
# in place of the `Cache` object. The submodules (projections, norms, MoE, block attention residuals, ...) are called
# as they are; only the code that reads or writes the cache is re-written.


def _short_conv(module, hidden_states, conv_state, conv_mask):
    """`Inkling2LoopShortConvolution.forward` with an explicit state of the last `kernel - 1` inputs."""
    input_dtype = hidden_states.dtype
    hidden_states = hidden_states.float()
    residual = hidden_states
    if conv_mask is not None:
        hidden_states = hidden_states * conv_mask[:, :, None]
    context = torch.cat([conv_state.float(), hidden_states.transpose(1, 2)], dim=-1)
    kernel = module.conv_kernel_size
    new_state = context[..., context.shape[-1] - (kernel - 1) :]
    out = F.conv1d(context, module.conv1d.weight.float(), None, groups=context.shape[1])
    out = out.transpose(1, 2)
    out = (out + residual) / math.sqrt(kernel + 1)
    return out.to(input_dtype), new_state


def _dynamic_short_conv(module, hidden_states, dynamic_input, conv_state, conv_mask):
    """`Inkling2LoopDynamicShortConvolution.forward` with an explicit state of the last `kernel - 1` inputs."""
    input_dtype = hidden_states.dtype
    batch_size, seq_len, hidden_size = hidden_states.shape
    kernel = module.conv_kernel_size
    dynamic_weights = module.weight_proj(dynamic_input).float()
    dynamic_weights = dynamic_weights.view(batch_size, seq_len, module.num_heads, 1, kernel)
    weights = module.static_weight.float().T.view(module.num_heads, -1, kernel) + dynamic_weights

    hidden_states = hidden_states.float()
    residual = hidden_states
    if conv_mask is not None:
        hidden_states = hidden_states * conv_mask[:, :, None]
    context = torch.cat([conv_state.float(), hidden_states.transpose(1, 2)], dim=-1)  # (B, C, kernel - 1 + S)
    total = context.shape[-1]
    new_state = context[..., total - (kernel - 1) :]
    # windows[..., lag] is the token `lag` steps back (slices instead of `unfold` for the frontend)
    windows = torch.stack([context[..., kernel - 1 - lag : total - lag] for lag in range(kernel)], dim=-1)
    windows = windows.transpose(1, 2).reshape(batch_size, seq_len, module.num_heads, -1, kernel)
    out = (windows * weights).sum(-1).reshape(batch_size, seq_len, hidden_size)
    out = (out + residual) / math.sqrt(2 * kernel + 1)
    return out.to(input_dtype), new_state


def _key_value(proj, hidden_states, conv_state, conv_mask):
    """`Inkling2LoopKeyValueProjection.forward`."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopDynamicShortConvolution

    states = proj.linear(hidden_states)
    if isinstance(proj.sconv, Inkling2LoopDynamicShortConvolution):
        states, new_state = _dynamic_short_conv(proj.sconv, states, hidden_states, conv_state, conv_mask)
    else:
        states, new_state = _short_conv(proj.sconv, states, conv_state, conv_mask)
    states = states.view(*states.shape[:-1], -1, proj.head_dim)
    return proj.norm(states).transpose(1, 2), new_state


def _attention(attn, q_in, k_in, v_in, ctx, conv_states, past_key, past_value):
    """Sliding / full attention of Inkling 2, with explicit key / value / conv states."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import eager_attention_forward

    batch_size, seq_len, _ = q_in.shape
    position_ids = ctx["position_ids"]
    query = attn.q_proj(q_in, position_ids)
    key, key_conv = _key_value(attn.k_proj, k_in, conv_states[0], ctx["conv_mask"])
    value, value_conv = _key_value(attn.v_proj, v_in, conv_states[1], ctx["conv_mask"])
    key = torch.cat([past_key.to(key.dtype), key], dim=-2)
    value = torch.cat([past_value.to(value.dtype), value], dim=-2)

    mask = ctx["sliding_mask"] if attn.is_sliding else ctx["full_mask"]
    position_bias = attn.relative_position_bias(q_in, ctx["relative_distance"], position_ids)
    sinks = attn.sink_proj(q_in).transpose(1, 2).unsqueeze(-1)
    attn_output, _ = eager_attention_forward(
        attn, query, key, value, mask.to(query.dtype), scaling=attn.scaling, position_bias=position_bias, sinks=sinks
    )
    attn_output = attn_output.reshape(batch_size, seq_len, -1).contiguous()
    return attn.o_proj(attn_output, q_in), key_conv, value_conv, key, value


def _decoder_layer(layer, hidden_states, block_states, messages, ctx, conv_states, past_key, past_value):
    """The four decoder layer classes of `inkling2_loop` in one function, see the transformers classes."""
    from transformers.models.inkling2_loop.modeling_inkling2_loop import Inkling2LoopFullAttention

    dtype = hidden_states.dtype
    block_residual = hidden_states
    if messages is not None:
        query_message, key_message, value_message, mlp_message = messages.unbind(-2)

    if isinstance(layer.self_attn, Inkling2LoopFullAttention):
        if layer.attention_input is None:
            q_states = k_states = v_states = hidden_states
        else:
            q_states, k_states, v_states = layer.attention_input(block_states, hidden_states)
        if messages is not None:
            q_states = layer.q_message_gate(q_states, query_message)
            k_states = layer.k_message_gate(k_states, key_message)
            v_states = layer.v_message_gate(v_states, value_message)
        q_in = layer.q_input_layernorm(q_states).to(dtype)
        k_in = layer.k_input_layernorm(k_states).to(dtype)
        v_in = layer.v_input_layernorm(v_states).to(dtype)
    else:
        if layer.attention_input is not None:
            hidden_states = layer.attention_input(block_states, hidden_states)[0]
        if messages is None:
            q_in = k_in = v_in = layer.input_layernorm(hidden_states).to(dtype)
        else:
            q_in = layer.input_layernorm(layer.q_message_gate(hidden_states, query_message)).to(dtype)
            k_in = layer.input_layernorm(layer.k_message_gate(hidden_states, key_message)).to(dtype)
            v_in = layer.input_layernorm(layer.v_message_gate(hidden_states, value_message)).to(dtype)

    hidden_states, key_conv, value_conv, key, value = _attention(
        layer.self_attn, q_in, k_in, v_in, ctx, conv_states, past_key, past_value
    )
    hidden_states, post_attention_conv = _short_conv(
        layer.post_attention_convolution, hidden_states, conv_states[2], ctx["conv_mask"]
    )

    residual = hidden_states = hidden_states.float()
    if layer.is_block_boundary:
        block_states = torch.cat([block_states, block_residual.unsqueeze(-2)], dim=-2)
    else:
        residual = hidden_states = block_residual.float() + hidden_states

    hidden_states = layer.mlp_input(block_states, hidden_states)[0]
    if messages is not None:
        hidden_states = layer.mlp_message_gate(hidden_states, mlp_message)
    hidden_states = layer.mlp(layer.post_attention_layernorm(hidden_states).to(dtype))
    hidden_states, post_mlp_conv = _short_conv(
        layer.post_mlp_convolution, hidden_states, conv_states[3], ctx["conv_mask"]
    )
    new_conv_states = [key_conv, value_conv, post_attention_conv, post_mlp_conv]
    return (residual + hidden_states).to(dtype), new_conv_states, key, value


def inkling2_loop_language_model_forward(
    text_model, lm_head, logit_softcap, inputs_embeds, attention_mask=None, position_ids=None, cache_params=None
):
    """
    Traceable `Inkling2LoopTextModel.forward` + lm head.

    Args:
        text_model: `Inkling2LoopTextModel`
        inputs_embeds: `(batch, seq, hidden)`, already embedded (and normed) tokens with merged image features
        attention_mask: `(batch, past + seq)` padding mask of the whole context
        position_ids: `(batch, seq)`
        cache_params: flat list of states, see the module docstring, or None for a stateless prefill
    Returns:
        logits, flat list of the updated states
    """
    config = text_model.config
    batch_size, seq_len, _ = inputs_embeds.shape
    dtype = inputs_embeds.dtype
    num_slots = num_cache_slots(config)

    if cache_params is not None:
        conv_flat = list(cache_params[: 4 * num_slots])
        conv_states = [conv_flat[4 * i : 4 * i + 4] for i in range(num_slots)]
        key_cache = list(cache_params[4 * num_slots :: 2])
        value_cache = list(cache_params[4 * num_slots + 1 :: 2])
    else:
        conv_shapes, kv_shapes = cache_slot_shapes(config, batch_size, 0)
        conv_states = [[torch.zeros(s, dtype=torch.float32) for s in slot] for slot in conv_shapes]
        key_cache = [torch.zeros(s, dtype=dtype) for s in kv_shapes]
        value_cache = [torch.zeros(s, dtype=dtype) for s in kv_shapes]

    past_len = key_cache[0].shape[2]
    if attention_mask is None:
        attention_mask = torch.ones(batch_size, past_len + seq_len, dtype=torch.int64)
    if position_ids is None:
        position_ids = torch.arange(past_len, past_len + seq_len).unsqueeze(0).expand(batch_size, -1)

    # masks: causal + padding (+ sliding window), relative distance q_pos - k_pos
    query_positions = torch.arange(past_len, past_len + seq_len)
    key_positions = torch.arange(attention_mask.shape[-1])
    relative_distance = query_positions[:, None] - key_positions[None, :]
    allowed = (relative_distance >= 0)[None, None] & attention_mask[:, None, None, :].bool()
    zero = torch.zeros((), dtype=torch.float32)
    full_mask = torch.where(allowed, zero, MASK_MIN)
    out_of_window = relative_distance >= config.sliding_window_size
    sliding_mask = torch.where(out_of_window[None, None], MASK_MIN, full_mask)
    ctx = {
        "position_ids": position_ids,
        "relative_distance": relative_distance,
        "full_mask": full_mask,
        "sliding_mask": sliding_mask,
        # padding mask of the new tokens, zeroes the inputs of the short convolutions (`conv_mask` in transformers)
        "conv_mask": attention_mask[:, -seq_len:].to(torch.float32),
    }

    new_conv = [None] * num_slots
    new_keys = [None] * num_slots
    new_values = [None] * num_slots

    def run(layer_idx, slot, hidden_states, block_states, messages=None):
        layer = text_model.layers[layer_idx]
        new_hidden, new_conv[slot], new_keys[slot], new_values[slot] = _decoder_layer(
            layer, hidden_states, block_states, messages, ctx, conv_states[slot], key_cache[slot], value_cache[slot]
        )
        if layer.is_block_boundary:
            block_states = torch.cat([block_states, hidden_states.unsqueeze(-2)], dim=-2)
        return new_hidden, block_states

    loop_start, loop_end = config.loop_layer_index_start, config.loop_layer_index_end
    num_loop_layers = loop_end - loop_start
    hidden_states = inputs_embeds
    block_states = inputs_embeds.new_zeros(batch_size, seq_len, 0, inputs_embeds.shape[-1])

    for layer_idx in range(loop_start):
        hidden_states, block_states = run(layer_idx, layer_idx, hidden_states, block_states)
    pre_loop_hidden_states, pre_loop_block_states = hidden_states, block_states
    num_pre_loop_blocks = pre_loop_block_states.shape[-2]

    for layer_idx in range(loop_start, loop_end):
        hidden_states, block_states = run(layer_idx, layer_idx, hidden_states, block_states)

    for loop_idx in range(1, config.loop_num_passes):
        previous_block_states = block_states[..., num_pre_loop_blocks + 1 :, :]
        previous_hidden_states = hidden_states
        hidden_states, block_states = pre_loop_hidden_states, pre_loop_block_states
        slot_offset = config.num_hidden_layers + (loop_idx - 1) * num_loop_layers
        for j in range(num_loop_layers):
            messages = text_model.message_input(previous_block_states, previous_hidden_states, j)
            hidden_states, block_states = run(loop_start + j, slot_offset + j, hidden_states, block_states, messages)

    for layer_idx in range(loop_end, config.num_hidden_layers):
        hidden_states, block_states = run(layer_idx, layer_idx, hidden_states, block_states)

    hidden_states = text_model.final_input(block_states, hidden_states)[0]
    hidden_states = text_model.norm(hidden_states).to(dtype)
    # lm_head must be called as a module: 16-bit weights of nn.Linear are replaced by placeholders during tracing
    logits = logit_softcap(lm_head(hidden_states).float())

    present = [state for slot in new_conv for state in slot]
    for key, value in zip(new_keys, new_values):
        present.extend([key, value])
    return logits, present


# --------------------------------------------------------------------------------------------------------------------
# Export configs, dummy inputs and patchers
# --------------------------------------------------------------------------------------------------------------------


def drop_dequantized_quantization_config(model) -> None:
    """
    The released checkpoints carry `quantization_config = {"quant_method": "modelopt", ...}`. transformers has no
    `modelopt` quantizer: it dequantizes the NVFP4 / MXFP8 experts while loading (`Inkling2LoopDequantizeExperts`) and
    leaves the config as a raw dict, which the OpenVINO PyTorch frontend then fails on (`.quant_method`). The loaded
    weights are plain floats, so the stale entry is removed (it is also kept out of the exported config.json).
    """
    for config in (model.config, getattr(model.config, "text_config", None)):
        quantization_config = getattr(config, "quantization_config", None)
        if isinstance(quantization_config, dict) and quantization_config.get("quant_method") == "modelopt":
            del config.quantization_config


class Inkling2LoopDummyPastKeyValuesGenerator(DummyInputGenerator):
    """`cache_params` of the language model: 4 conv states per cache slot, then key / value pairs."""

    SUPPORTED_INPUT_NAMES = ("cache_params",)

    def __init__(
        self,
        task: str,
        normalized_config,
        batch_size: int = DEFAULT_DUMMY_SHAPES["batch_size"],
        sequence_length: int = DEFAULT_DUMMY_SHAPES["sequence_length"],
        **kwargs,
    ):
        self.task = task
        self.config = normalized_config.config
        self.batch_size = batch_size
        self.sequence_length = sequence_length

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        conv_shapes, kv_shapes = cache_slot_shapes(self.config, self.batch_size, self.sequence_length)
        states = []
        for slot in conv_shapes:
            states.extend(self.random_float_tensor(shape, framework=framework, dtype="fp32") for shape in slot)
        for shape in kv_shapes:
            states.append(self.random_float_tensor(shape, framework=framework, dtype=float_dtype))
            states.append(self.random_float_tensor(shape, framework=framework, dtype=float_dtype))
        return states


class Inkling2LoopLanguageModelPatcher(OVDecoderModelPatcher):
    """Language model of `Inkling2LoopForConditionalGeneration` (or `Inkling2LoopForCausalLM`)."""

    def __init__(self, config, model, model_kwargs: Optional[Dict[str, Any]] = None):
        super().__init__(config, model, model_kwargs)
        drop_dequantized_quantization_config(model)
        inner = model.model
        text_model = inner.language_model if hasattr(inner, "language_model") else inner

        def patched_forward(
            inputs_embeds: torch.FloatTensor,
            attention_mask: Optional[torch.Tensor] = None,
            position_ids: Optional[torch.LongTensor] = None,
            cache_params=None,
        ):
            logits, present = inkling2_loop_language_model_forward(
                text_model,
                self._model.lm_head,
                self._model.logit_softcap,
                inputs_embeds,
                attention_mask,
                position_ids,
                cache_params,
            )
            outputs = {"logits": logits}
            if cache_params is not None:
                outputs["present_key_values"] = present
            return outputs

        # the exporter orders the traced inputs by the signature of `orig_forward`, so it must be the patched one
        self.patched_forward = patched_forward
        self.model_orig_forward = self.orig_forward
        self.orig_forward = patched_forward

    def __enter__(self):
        super().__enter__()
        # dense batched experts: no data dependent loop over the hit experts, and the OpenVINO MoE fusion pattern
        register_ov_batched_mm(self)

    def __exit__(self, exc_type, exc_value, traceback):
        super().__exit__(exc_type, exc_value, traceback)
        setattr(self._model, self.orig_forward_name, self.model_orig_forward)
        self._model.set_experts_implementation("eager")


@ov_model_configs.register_in_tasks_manager(
    TEXT_MODEL_TYPE, *["text-generation", "text-generation-with-past"], library_name="transformers"
)
class Inkling2LoopTextOpenVINOConfig(TextDecoderWithPositionIdsOpenVINOConfig):
    """Language model of Inkling 2 (`inkling2_loop_text`): hybrid KV cache + short convolution states."""

    MIN_TRANSFORMERS_VERSION = "5.25.0"
    NORMALIZED_CONFIG_CLASS = NormalizedTextConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyTextInputGenerator, Inkling2LoopDummyPastKeyValuesGenerator)
    DUMMY_PKV_GENERATOR_CLASS = Inkling2LoopDummyPastKeyValuesGenerator
    _MODEL_PATCHER = Inkling2LoopLanguageModelPatcher

    def add_past_key_values(self, inputs_or_outputs: Dict[str, Dict[int, str]], direction: str):
        if direction not in ["inputs", "outputs"]:
            raise ValueError(f'direction must either be "inputs" or "outputs", but {direction} was given')
        if direction == "inputs":
            sequence_name, prefix = "past_sequence_length", "cache_params.past"
        else:
            sequence_name, prefix = "past_sequence_length + sequence_length", "cache_params.present"
        num_slots = num_cache_slots(self._config)
        for i in range(4 * num_slots):
            inputs_or_outputs[f"{prefix}.conv.{i}"] = {0: "batch_size"}
        for i in range(num_slots):
            inputs_or_outputs[f"{prefix}.key.{i}"] = {0: "batch_size", 2: sequence_name}
            inputs_or_outputs[f"{prefix}.value.{i}"] = {0: "batch_size", 2: sequence_name}

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        common_inputs = {
            "input_ids": {0: "batch_size", 1: "sequence_length"},
            # covers past + new tokens: a distinct dimension name from input_ids
            "attention_mask": {0: "batch_size", 1: "past_sequence_length + sequence_length"},
            "position_ids": {0: "batch_size", 1: "sequence_length"},
        }
        if self.use_past_in_inputs:
            self.add_past_key_values(common_inputs, direction="inputs")
        return common_inputs

    def generate_dummy_inputs(self, framework: str = "pt", **kwargs):
        generators = self._create_dummy_input_generator_classes(**kwargs)
        text_generator = generators[0]
        input_ids = text_generator.generate("input_ids", framework=framework, int_dtype=self.int_dtype)
        batch_size, seq_len = input_ids.shape
        dummy = {"input_ids": input_ids}
        past_len = 0
        if self.use_past_in_inputs:
            pkv_generator = next(g for g in generators if isinstance(g, Inkling2LoopDummyPastKeyValuesGenerator))
            dummy["cache_params"] = pkv_generator.generate("cache_params", framework, float_dtype=self.float_dtype)
            past_len = pkv_generator.sequence_length
        dummy["attention_mask"] = torch.ones(batch_size, past_len + seq_len, dtype=torch.int64)
        dummy["position_ids"] = torch.arange(past_len, past_len + seq_len).unsqueeze(0).expand(batch_size, -1)
        return dummy


class Inkling2LoopVisionEmbeddingsPatcher(ModelPatcher):
    """
    `Inkling2VisionModel.forward` + merger for a single image (or video clip): no python logic on `image_grid_thw`.
    The position embedding interpolation taps and the rope positions are inputs computed on the host with the
    transformers helpers (`inkling2_vision_host_inputs`).
    """

    def __init__(self, config, model, model_kwargs: Optional[Dict[str, Any]] = None):
        super().__init__(config, model, model_kwargs)
        tower = model.model.vision_tower

        def patched_forward(pixel_values, interp_indices, interp_weights, vision_position_ids):
            emb = tower.embeddings
            merge, patch = emb.merge_size, emb.patch_size
            pixel_values = pixel_values.to(emb.patch_embedding.weight.dtype)
            patches = pixel_values.reshape(-1, merge, patch, merge, patch, pixel_values.shape[-1]).transpose(2, 3)
            patch_embeddings = emb.patch_embedding(patches.reshape(-1, emb.patch_embedding.in_features))
            position_embeddings = (emb.position_embedding(interp_indices) * interp_weights[:, :, None]).sum(1)
            patch_embeddings = patch_embeddings + position_embeddings.to(patch_embeddings.dtype)
            cls_embedding = (emb.class_embedding + emb.cls_position_embedding).to(patch_embeddings.dtype)
            hidden_states = torch.cat([cls_embedding[None], patch_embeddings], dim=0)
            hidden_states = tower.pre_layernorm(hidden_states)

            position_embeddings = tower.rotary_emb(hidden_states, vision_position_ids)
            for layer in tower.layers:
                hidden_states = _vision_layer(layer, hidden_states, position_embeddings)

            patch_states = hidden_states[1:]
            features = tower.merger(patch_states.reshape(-1, merge**2 * hidden_states.shape[-1]))
            return {"last_hidden_state": features}

        self.patched_forward = patched_forward
        self.model_orig_forward = self.orig_forward
        self.orig_forward = patched_forward

    def __exit__(self, exc_type, exc_value, traceback):
        super().__exit__(exc_type, exc_value, traceback)
        setattr(self._model, self.orig_forward_name, self.model_orig_forward)


def _vision_layer(layer, hidden_states, position_embeddings):
    """`Inkling2VisionEncoderLayer.forward` for one sequence (one image)."""
    from transformers.models.inkling2.modeling_inkling2 import apply_rotary_pos_emb_vision

    attn = layer.self_attn
    residual = hidden_states
    hidden_states = layer.layernorm_before(hidden_states)
    seq_len = hidden_states.shape[0]
    query = attn.q_proj(hidden_states).view(seq_len, attn.num_heads, attn.head_dim)
    key = attn.k_proj(hidden_states).view(seq_len, attn.num_heads, attn.head_dim)
    value = attn.v_proj(hidden_states).view(seq_len, attn.num_heads, attn.head_dim)
    cos, sin = position_embeddings
    query, key = apply_rotary_pos_emb_vision(query, key, cos, sin)
    query, key, value = (t.transpose(0, 1).unsqueeze(0) for t in (query, key, value))
    weights = torch.matmul(query, key.transpose(2, 3)) * attn.scaling
    weights = F.softmax(weights, dim=-1, dtype=torch.float32).to(query.dtype)
    out = torch.matmul(weights, value).transpose(1, 2).reshape(seq_len, -1)
    hidden_states = residual + layer.lambda_1 * attn.out_proj(out)
    residual = hidden_states
    hidden_states = layer.mlp(layer.layernorm_after(hidden_states))
    return residual + layer.lambda_2 * hidden_states


def inkling2_vision_host_inputs(vision_config, image_grid_thw: torch.Tensor):
    """
    Host-side inputs of the vision embeddings model for ONE image: `image_grid_thw` of shape (1, 3) or (3,), counted
    in language model image tokens. Same helpers and arguments as `Inkling2VisionModel.forward`.
    """
    from transformers.vision_utils import get_vision_interpolation_indices_and_weights, get_vision_position_ids

    merge = vision_config.spatial_merge_size
    grid = torch.as_tensor(image_grid_thw).reshape(1, 3).cpu()
    patch_grid_thw = grid * torch.tensor([1, merge, merge])
    indices, weights = get_vision_interpolation_indices_and_weights(
        patch_grid_thw,
        num_grid_per_side=vision_config.posemb_grid_size,
        mode="bilinear",
        align_corners=False,
        spatial_merge_size=merge,
    )
    position_ids = get_vision_position_ids(patch_grid_thw, merge)
    # class token at (0, 0), patches are 1-indexed
    position_ids = torch.cat([position_ids.new_zeros(1, 2), position_ids + 1], dim=0)
    return {
        "interp_indices": indices.to(torch.int64),
        "interp_weights": weights.to(torch.float32),
        "vision_position_ids": position_ids.to(torch.int64),
    }


class DummyInkling2VisionInputGenerator(DummyInputGenerator):
    """Inputs of the vision embeddings model for one image of `GRID_H x GRID_W` language model tokens."""

    SUPPORTED_INPUT_NAMES = ("pixel_values", "interp_indices", "interp_weights", "vision_position_ids")
    # height != width keeps the two axes from being mixed up in the traced graph
    GRID_H, GRID_W = 2, 3

    def __init__(self, task: str, normalized_config, batch_size: int = 1, **kwargs):
        self.task = task
        config = normalized_config.config
        self.vision_config = config.vision_config if hasattr(config, "vision_config") else config
        merge = self.vision_config.spatial_merge_size
        self.side = merge * self.vision_config.patch_size
        self.host = inkling2_vision_host_inputs(self.vision_config, torch.tensor([1, self.GRID_H, self.GRID_W]))

    def generate(self, input_name: str, framework: str = "pt", int_dtype: str = "int64", float_dtype: str = "fp32"):
        if input_name == "pixel_values":
            shape = [self.GRID_H * self.GRID_W, self.side, self.side, self.vision_config.num_channels]
            return self.random_float_tensor(shape, min_value=-1, max_value=1, framework=framework, dtype=float_dtype)
        return self.host[input_name]


@ov_model_configs.register_in_tasks_manager(MODEL_TYPE, *["image-text-to-text"], library_name="transformers")
class Inkling2LoopOpenVINOConfig(BaseVLMOpenVINOConfig):
    MIN_TRANSFORMERS_VERSION = "5.25.0"
    NORMALIZED_CONFIG_CLASS = NormalizedVisionConfig
    DUMMY_INPUT_GENERATOR_CLASSES = (DummyInkling2VisionInputGenerator,)

    def __init__(
        self,
        config,
        task: str = "feature-extraction",
        int_dtype: str = "int64",
        float_dtype: str = "fp32",
        behavior: VLMConfigBehavior = VLMConfigBehavior.VISION_EMBEDDINGS,
        preprocessors: Optional[List[Any]] = None,
        **kwargs,
    ):
        super().__init__(
            config=config,
            task=task,
            int_dtype=int_dtype,
            float_dtype=float_dtype,
            behavior=behavior,
            preprocessors=preprocessors,
        )
        self._orig_config = config

    @property
    def inputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {
            "pixel_values": {0: "num_image_tokens"},
            "interp_indices": {0: "num_patches"},
            "interp_weights": {0: "num_patches"},
            "vision_position_ids": {0: "num_patches + 1"},
        }

    @property
    def outputs(self) -> Dict[str, Dict[int, str]]:
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return {}
        return {"last_hidden_state": {0: "num_image_tokens"}}

    def with_behavior(self, behavior: Union[str, VLMConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)
        text_config = self._orig_config.text_config
        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            return get_vlm_text_embeddings_config(TEXT_MODEL_TYPE, text_config, self.int_dtype, self.float_dtype)
        if behavior == VLMConfigBehavior.LANGUAGE:
            return get_vlm_text_generation_config(
                TEXT_MODEL_TYPE,
                text_config,
                self.int_dtype,
                self.float_dtype,
                model_patcher=Inkling2LoopLanguageModelPatcher,
            )
        return super().with_behavior(behavior)

    def get_model_for_behavior(self, model, behavior: Union[str, VLMConfigBehavior]):
        if isinstance(behavior, str) and not isinstance(behavior, VLMConfigBehavior):
            behavior = VLMConfigBehavior(behavior)
        drop_dequantized_quantization_config(model)
        if behavior == VLMConfigBehavior.TEXT_EMBEDDINGS:
            text_embedding = model.get_input_embeddings()
            text_embedding.config = model.config.text_config
            return text_embedding
        # the language model patcher needs lm_head / logit_softcap of the full model
        return model

    def patch_model_for_export(self, model, model_kwargs: Optional[Dict[str, Any]] = None):
        model_kwargs = model_kwargs or {}
        if self._behavior != VLMConfigBehavior.VISION_EMBEDDINGS:
            return super().patch_model_for_export(model, model_kwargs)
        return Inkling2LoopVisionEmbeddingsPatcher(self, model, model_kwargs)


# model type lists: mutated in place, every optimum module imported them by reference
for _name, _value in (
    ("MULTI_MODAL_TEXT_GENERATION_MODELS", MODEL_TYPE),
    ("SSM_MODELS", MODEL_TYPE),
    ("SSM_MODELS", TEXT_MODEL_TYPE),
):
    _lst = getattr(ov_export_utils, _name)
    if _value not in _lst:
        _lst.append(_value)


# --------------------------------------------------------------------------------------------------------------------
# Runtime: OVModelForVisualCausalLM
# --------------------------------------------------------------------------------------------------------------------


def _register_runtime():
    from optimum.intel.openvino import modeling_visual_language as mvl

    class _OVInkling2LoopForCausalLM(mvl.OVModelForVisualCausalLM):
        """
        Inkling 2. Images are encoded one at a time by the vision embeddings model; the projected features replace
        the image placeholder tokens. 1D positions, no rope index computation.
        """

        def get_vision_embeddings(self, pixel_values, image_grid_thw=None, **kwargs):
            if image_grid_thw is None:
                raise ValueError("`image_grid_thw` is required with `pixel_values` for Inkling 2")
            vision_config = self.config.vision_config
            pixel_values = torch.as_tensor(pixel_values, dtype=torch.float32)
            features, offset = [], 0
            for grid in torch.as_tensor(image_grid_thw).reshape(-1, 3):
                num_tokens = int(grid.prod())
                inputs = inkling2_vision_host_inputs(vision_config, grid)
                inputs["pixel_values"] = pixel_values[offset : offset + num_tokens]
                offset += num_tokens
                pixels = inputs.pop("pixel_values")
                features.append(torch.from_numpy(self.vision_embeddings(pixels, **inputs).last_hidden_state))
            if offset != pixel_values.shape[0]:
                raise ValueError("pixel values and image_grid_thw disagree")
            return torch.cat(features, dim=0)

        def get_multimodal_embeddings(
            self, input_ids, pixel_values=None, attention_mask=None, position_ids=None, image_grid_thw=None, **kwargs
        ):
            inputs_embeds = kwargs.pop("inputs_embeds", None)
            if inputs_embeds is None:
                inputs_embeds = torch.from_numpy(self.get_text_embeddings(input_ids))
            if pixel_values is not None:
                image_embeds = self.get_vision_embeddings(pixel_values, image_grid_thw)
                image_mask = input_ids == self.config.image_token_id
                if int(image_mask.sum()) != image_embeds.shape[0]:
                    raise ValueError("image token count does not match the image features")
                inputs_embeds[image_mask] = image_embeds.to(inputs_embeds.dtype)
            return inputs_embeds, attention_mask, position_ids

        def prepare_inputs_for_generation(
            self, input_ids, past_key_values=None, inputs_embeds=None, pixel_values=None, attention_mask=None, **kwargs
        ):
            model_inputs = super().prepare_inputs_for_generation(
                input_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                pixel_values=pixel_values,
                attention_mask=attention_mask,
                **kwargs,
            )
            if past_key_values is not None:
                # image features are merged into the prompt only at the prefill step
                model_inputs["pixel_values"] = None
            return model_inputs

        @staticmethod
        def preprocess_inputs(
            text: str,
            image=None,
            processor=None,
            tokenizer=None,
            config=None,
            video=None,
            audio=None,
        ):
            if processor is None:
                raise ValueError("Processor is required.")
            if video is not None or audio is not None:
                raise ValueError("Inkling 2 accepts text and image inputs only")
            content = ([{"type": "image"}] if image is not None else []) + [{"type": "text", "text": text}]
            prompt = processor.apply_chat_template(
                [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
            )
            return processor(text=[prompt], images=image, return_tensors="pt")

    mvl.MODEL_TYPE_TO_CLS_MAPPING[MODEL_TYPE] = _OVInkling2LoopForCausalLM
    return _OVInkling2LoopForCausalLM


OVInkling2LoopForCausalLM = _register_runtime()
