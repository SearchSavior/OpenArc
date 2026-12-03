"""Export baidu/Unlimited-SVG (image to editable SVG) to OpenVINO IR for OpenArc.

The export loads the checkpoint with its own remote code, which runs on transformers 4.46.3; serving needs none of
it. Without changing the project environment:

    uv run --with "transformers==4.46.3" --with addict --with easydict --with einops \\
        python -m src.engine.openvino.unlimited_svg.export \\
        --model baidu/Unlimited-SVG --output models/Unlimited-SVG-int8 --weight-format int8 --trust-remote-code

The output folder holds one IR per part and the checkpoint files the engine reads:

- openvino_vision_embeddings_model.xml  pixel_values [1, 3, S, S] -> [1, N, D]: the image's tokens, ready to splice
  in. SAM ViT-B and CLIP-L over one global view of side S (2048), the linear projector, a newline token after every
  row of the feature grid and the view separator last (N = R * (R + 1) + 1, R = S / 64): the reference's no-crop path.
- openvino_text_embeddings_model.xml    input_ids [1, T] -> inputs_embeds [1, T, D]
- openvino_language_model.xml           stateful DeepSeek-V2 MoE decoder: inputs_embeds [1, T, D] and
  position_ids [1, T] -> logits [1, V] at the last position; the KV cache lives in the model's state.
- config.json, tokenizer.json, tokenizer_config.json, special_tokens_map.json, LICENSE,
  openarc_unlimited_svg.json (what was exported, and the constants the engine builds inputs with)

The traced forwards are written for export: interpolated position tables are computed here and enter the graph as
constants, and no branch depends on data. SAM's global-attention layers attend over S/16 squared tokens (16384 at
2048), and their decomposed relative-position bias is folded into the query and key (`rel_pos_attention`) so the
attention never materialises a [heads, 16384, 16384] bias. The MoE experts are written in the tiled 3-GEMM form
OpenVINO's ConvertTiledMoeBlockTo3GatherMatmuls matches (`Experts`), so the plugin computes only the routed experts.

Memory: the expert weights are stacked once, in f16, and traced as constants that share that memory; the export
peaks at about 9 GB above the memory-mapped checkpoint.
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

logger = logging.getLogger(__name__)

# the checkpoint files the engine reads besides the IRs
CHECKPOINT_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "LICENSE")
MANIFEST = "openarc_unlimited_svg.json"
WEIGHT_FORMATS = ("fp16", "int8", "int4")
# the reference's no-crop view (infer_hf.py: base_size = image_size = 2048, crop_mode = False)
IMAGE_SIZE = 2048
IMAGE_MEAN = (0.5, 0.5, 0.5)
IMAGE_STD = (0.5, 0.5, 0.5)
PAD_COLOR = (127, 127, 127)  # ImageOps.pad's fill: int(0.5 * 255) per channel
IMAGE_TOKEN = "<image>"
PROMPT = "<image> SVG:"  # the prompt the model was trained on (UnlimitedSVGForCausalLM.infer, sft_format "plain")


# --------------------------------------------------------------------------- #
# vision: SAM ViT-B -> CLIP-L -> projector, one global view
# --------------------------------------------------------------------------- #


class FoldedAttention(nn.Module):
    """Plain attention over the folded query and key (`rel_pos_attention`). The converter emits OpenVINO's
    ScaledDotProductAttention for it directly (`folded_attention_extensions`): tracing runs the forward on real
    inputs, and eager attention over 16384 tokens would hold the full score matrix (13 GB in f32)."""

    op = "UnlimitedSVGFoldedAttention"

    def __init__(self, scale: float):
        super().__init__()
        self.scale = scale

    def forward(self, query, key, value):
        return F.scaled_dot_product_attention(query, key, value, scale=self.scale)


def folded_attention_extensions(scale: float) -> list:
    """`FoldedAttention` as one ScaledDotProductAttention op; during tracing it only gives its output's shape."""
    import numpy as np
    from openvino import opset13 as ops
    from openvino.frontend.pytorch import ConversionExtension, ModuleExtension

    def convert(context):
        query, key, value = (context.get_input(i) for i in range(3))
        factor = ops.convert_like(ops.constant(np.array(scale, dtype=np.float32)), query)
        return [ops.scaled_dot_product_attention(query, key, value, scale=factor).output(0)]

    return [ModuleExtension(FoldedAttention, FoldedAttention.op,
                            evaluate=lambda module, query, key, value: torch.zeros_like(value)),
            ConversionExtension(FoldedAttention.op, convert)]


def rel_pos_attention(attn: nn.Module, x: torch.Tensor, rel_h_table: torch.Tensor, rel_w_table: torch.Tensor,
                      sdpa: FoldedAttention) -> torch.Tensor:
    """SAM's attention with decomposed relative positions (deepencoder.Attention), without a dense bias.

    The reference adds bias[(i, j), (k, l)] = q_ij . Rh[i, k] + q_ij . Rw[j, l] to the scores. Both terms are dot
    products with a one-hot of the key's row or column, so appending (q . Rh) / scale and (q . Rw) / scale to the
    query and the one-hots to the key gives the same scores from one plain attention: the plugin's fused SDPA, with
    memory linear in the tokens. `rel_h_table` [H, H, C] and `rel_w_table` [W, W, C] are get_rel_pos's tables."""
    b, height, width, _ = x.shape
    heads = attn.num_heads
    qkv = attn.qkv(x).reshape(b, height * width, 3, heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv[0], qkv[1], qkv[2]  # [B, heads, N, C]
    head_dim = q.shape[-1]
    scale = head_dim ** -0.5
    grid_q = q.reshape(b, heads, height, width, head_dim)
    # einsum("bnhwc,hkc->bnhwk") and einsum("bnhwc,wkc->bnhwk") as matmuls
    rel_h = torch.matmul(grid_q, rel_h_table.transpose(1, 2).to(q.dtype))  # [B, heads, H, W, H]
    rel_w = torch.matmul(grid_q.transpose(2, 3), rel_w_table.transpose(1, 2).to(q.dtype)).transpose(2, 3)
    n = height * width
    keys = torch.arange(n)
    one_hot_h = F.one_hot(torch.div(keys, width, rounding_mode="floor"), height).to(q.dtype)
    one_hot_w = F.one_hot(keys % width, width).to(q.dtype)
    q_aug = torch.cat([q, rel_h.reshape(b, heads, n, height) / scale, rel_w.reshape(b, heads, n, width) / scale], -1)
    k_aug = torch.cat([k, one_hot_h.expand(b, heads, n, height), one_hot_w.expand(b, heads, n, width)], -1)
    out = sdpa(q_aug, k_aug, v)
    out = out.view(b, heads, height, width, -1).permute(0, 2, 3, 1, 4).reshape(b, height, width, -1)
    return attn.proj(out)


class VisionEmbeddings(nn.Module):
    """pixel_values [1, 3, S, S] (normalized, the padded global view) -> [1, R * (R + 1) + 1, D]: the reference's
    no-crop `global_local_features` (UnlimitedSVGModel.forward), newline tokens and view separator included."""

    def __init__(self, model: nn.Module, image_size: int):
        super().__init__()
        deepencoder = _deepencoder_module(model)
        self.sam = model.sam_model
        self.clip = model.vision_model
        self.projector = model.projector
        self.image_newline = model.image_newline
        self.view_separator = model.view_seperator
        sam, clip = self.sam, self.clip
        grid = image_size // sam.patch_embed.proj.kernel_size[0]
        dtype = sam.pos_embed.dtype
        # constants: the position tables the reference interpolates on every forward
        self.register_buffer("sam_pos", deepencoder.get_abs_pos_sam(sam.pos_embed, grid).detach().to(dtype))
        self.rel_tables = []
        for block in sam.blocks:
            size = block.window_size or grid
            attn = block.attn
            self.rel_tables.append((deepencoder.get_rel_pos(size, size, attn.rel_pos_h).detach(),
                                    deepencoder.get_rel_pos(size, size, attn.rel_pos_w).detach()))
        clip_tokens = (grid // 4) ** 2 + 1  # SAM's neck and two stride-2 convs: grid / 4 a side, plus CLS
        embeddings = clip.embeddings
        # the position table itself, not looked up through `position_ids`: that buffer is not in the checkpoint
        self.register_buffer("clip_pos", deepencoder.get_abs_pos(
            embeddings.position_embedding.weight[None], clip_tokens).detach())
        head_dim = sam.blocks[0].attn.qkv.out_features // 3 // sam.blocks[0].attn.num_heads
        self.scale = head_dim ** -0.5
        self.attention = FoldedAttention(self.scale)
        self.window_partition = deepencoder.window_partition
        self.window_unpartition = deepencoder.window_unpartition

    def _sam(self, pixel_values):
        sam = self.sam
        x = sam.patch_embed(pixel_values) + self.sam_pos
        for block, (rel_h, rel_w) in zip(sam.blocks, self.rel_tables):
            shortcut = x
            x = block.norm1(x)
            if block.window_size > 0:
                height, width = x.shape[1], x.shape[2]
                x, pad_hw = self.window_partition(x, block.window_size)
                x = rel_pos_attention(block.attn, x, rel_h, rel_w, self.attention)
                x = self.window_unpartition(x, block.window_size, pad_hw, (height, width))
            else:
                x = rel_pos_attention(block.attn, x, rel_h, rel_w, self.attention)
            x = shortcut + x
            x = x + block.mlp(block.norm2(x))
        x = sam.neck(x.permute(0, 3, 1, 2))
        return sam.net_3(sam.net_2(x))  # [1, 1024, R, R]

    def _clip(self, sam_features):
        clip = self.clip
        patches = sam_features.flatten(2).transpose(1, 2)
        cls = clip.embeddings.class_embedding.to(patches.dtype).expand(patches.shape[0], 1, -1)
        hidden = torch.cat([cls, patches], dim=1) + self.clip_pos.to(patches.dtype)
        hidden = clip.pre_layrnorm(hidden)
        for layer in clip.transformer.layers:
            hidden = layer(hidden)
        return hidden

    def forward(self, pixel_values):
        pixel_values = pixel_values.to(self.sam_pos.dtype)
        sam_features = self._sam(pixel_values)
        clip_features = self._clip(sam_features)
        features = torch.cat((clip_features[:, 1:], sam_features.flatten(2).permute(0, 2, 1)), dim=-1)
        features = self.projector(features)  # [1, R * R, D]
        _, tokens, dim = features.shape
        side = int(tokens ** 0.5)
        grid = features.view(side, side, dim)
        newline = self.image_newline.to(grid.dtype)[None, None, :].expand(side, 1, dim)
        grid = torch.cat([grid, newline], dim=1).reshape(side * (side + 1), dim)
        out = torch.cat([grid, self.view_separator.to(grid.dtype)[None, :]], dim=0)
        return out[None]


def _deepencoder_module(model: nn.Module):
    import sys

    return sys.modules[type(model.sam_model).__module__]


# --------------------------------------------------------------------------- #
# language model: the DeepSeek-V2 MoE decoder (MHA, use_mla false) with a KV cache
# --------------------------------------------------------------------------- #


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


class ExpertMatMul(nn.Module):
    """x [E, T, K] times the stacked weights w [E, N, K] transposed -> [E, T, N]. The converter emits one
    MatMul(transpose_b=True) over the weights as they are, the form OpenVINO's MoE fusion matches
    (`expert_matmul_extensions`); during tracing it only gives its output's shape, so neither a transposed copy of
    the stacks nor the dense all-experts product is made."""

    op = "UnlimitedSVGExpertMatMul"

    def forward(self, x, weight):
        return torch.bmm(x, weight.to(x.dtype).transpose(1, 2))


def expert_matmul_extensions() -> list:
    from openvino import opset13 as ops
    from openvino.frontend.pytorch import ConversionExtension, ModuleExtension

    def convert(context):
        x, weight = context.get_input(0), context.get_input(1)
        return [ops.matmul(x, ops.convert_like(weight, x), transpose_a=False, transpose_b=True).output(0)]

    def evaluate(module, x, weight):
        return torch.zeros(x.shape[0], x.shape[1], weight.shape[1], dtype=torch.float32)

    return [ModuleExtension(ExpertMatMul, ExpertMatMul.op, evaluate=evaluate),
            ConversionExtension(ExpertMatMul.op, convert)]


class Experts(nn.Module):
    """A DeepseekV2MoE's routed experts as stacked weights, in the tiled 3-GEMM form OpenVINO's
    ConvertTiledMoeBlockTo3GatherMatmuls matches: the hidden states tiled once per expert, separate gate and up
    batched matmuls over weights in Linear layout ([E, out, in], used transposed), SiLU(gate) * up, the down matmul,
    then the per-expert outputs weighted by a dense routing matrix (zero off the top-k) and summed. The plugin turns
    it into gather-matmuls that compute only each token's routed experts.

    The batched matmuls are `ExpertMatMul`, converted with `expert_matmul_extensions`."""

    def __init__(self, moe: nn.Module):
        super().__init__()
        experts = moe.experts
        inter, dim = experts[0].gate_proj.weight.shape
        probe = torch.linspace(-6, 6, 25)
        if not torch.allclose(experts[0].act_fn(probe), F.silu(probe)):
            raise ValueError(f"the experts' activation is not SiLU ({experts[0].act_fn}): the 3-GEMM form is SwiGLU")
        # f16 stacks (the decompression pattern OpenVINO and NNCF expect of 16-bit constants), filled in place. Plain
        # attributes, not buffers: OpenVINO's 16-bit tracing patch casts a module's 16-bit buffers to f32 (9.6 GB for
        # these), while an unregistered tensor is traced as an f16 constant that shares this memory.
        self.gate = torch.empty(len(experts), inter, dim, dtype=torch.float16)  # [E, I, D]
        self.up = torch.empty(len(experts), inter, dim, dtype=torch.float16)  # [E, I, D]
        self.down = torch.empty(len(experts), dim, inter, dtype=torch.float16)  # [E, D, I]
        with torch.no_grad():
            for i, expert in enumerate(experts):
                self.gate[i] = expert.gate_proj.weight
                self.up[i] = expert.up_proj.weight
                self.down[i] = expert.down_proj.weight
        self.matmul = ExpertMatMul()

    def forward(self, hidden, top_k_index, top_k_weights):
        tokens, dim = hidden.shape
        experts = self.gate.shape[0]
        routing = torch.zeros(tokens, experts, dtype=hidden.dtype)
        routing = routing.scatter(1, top_k_index, top_k_weights.to(hidden.dtype))
        expanded = hidden.repeat(experts, 1).view(experts, tokens, dim)
        gate = self.matmul(expanded, self.gate)
        up = self.matmul(expanded, self.up)
        out = self.matmul(F.silu(gate) * up, self.down)  # [E, T, D]
        out = out.view(experts, tokens, -1, dim) * routing.transpose(0, 1).view(experts, tokens, -1)[..., None]
        return out.sum(dim=0).view(tokens, dim)


class MoE(nn.Module):
    """DeepseekV2MoE at inference: softmax gate in f32, greedy top-k, (optional) renormalisation and scaling, routed
    experts plus the shared experts."""

    def __init__(self, moe: nn.Module):
        super().__init__()
        gate = moe.gate
        if gate.scoring_func != "softmax" or gate.topk_method != "greedy":
            raise ValueError(f"unsupported MoE gate: scoring {gate.scoring_func}, top-k method {gate.topk_method}")
        self.top_k, self.norm_topk_prob, self.scaling = gate.top_k, gate.norm_topk_prob, gate.routed_scaling_factor
        self.register_buffer("gate_weight", gate.weight.detach().float())
        self.experts = Experts(moe)
        self.shared = getattr(moe, "shared_experts", None)

    def forward(self, hidden):
        b, t, dim = hidden.shape
        flat = hidden.reshape(-1, dim)
        scores = F.linear(flat.float(), self.gate_weight).softmax(dim=-1)
        weights, index = torch.topk(scores, k=self.top_k, dim=-1)
        if self.top_k > 1 and self.norm_topk_prob:
            weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
        weights = weights * self.scaling
        out = self.experts(flat, index, weights).view(b, t, dim)
        if self.shared is not None:
            out = out + self.shared(hidden)
        return out


class LanguageModel(nn.Module):
    """The decoder over inputs_embeds with an explicit KV cache, made stateful after conversion.

    Inputs: inputs_embeds [1, T, D], position_ids [1, T], then past_key_values.{i}.key / .value [1, Hkv, P, Dh] per
    layer. Outputs: logits [1, V] for the last position (f32), then present.{i}.key / .value [1, Hkv, P + T, Dh].
    Causal over the cache and the new tokens; RoPE from position_ids in f32."""

    def __init__(self, causal_lm: nn.Module):
        super().__init__()
        body = causal_lm.model
        self.layers = body.layers
        self.final_norm = body.norm
        self.lm_head = causal_lm.lm_head
        attn = self.layers[0].self_attn
        self.heads, self.kv_heads, self.head_dim = attn.num_heads, attn.num_key_value_heads, attn.head_dim
        self.register_buffer("inv_freq", attn.rotary_emb.inv_freq.detach().float().clone())
        self.mlps = nn.ModuleList([MoE(layer.mlp) if hasattr(layer.mlp, "gate") else layer.mlp
                                   for layer in self.layers])

    def forward(self, inputs_embeds, position_ids, *past):
        b, t, _ = inputs_embeds.shape
        freqs = position_ids[:, :, None].float() * self.inv_freq[None, None, :]
        emb = torch.cat((freqs, freqs), dim=-1)
        cos, sin = emb.cos()[:, None], emb.sin()[:, None]  # [B, 1, T, Dh]
        past_len = past[0].shape[2]
        keys = torch.arange(past_len + t)
        queries = torch.arange(t) + past_len
        causal = keys[None, :] <= queries[:, None]  # [T, P + T]
        hidden = inputs_embeds
        presents = []
        for i, (layer, mlp) in enumerate(zip(self.layers, self.mlps)):
            attn = layer.self_attn
            x = layer.input_layernorm(hidden)
            q = attn.q_proj(x).view(b, t, self.heads, self.head_dim).transpose(1, 2)
            k = attn.k_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
            v = attn.v_proj(x).view(b, t, self.kv_heads, self.head_dim).transpose(1, 2)
            dtype = q.dtype
            q = (q.float() * cos + rotate_half(q.float()) * sin).to(dtype)
            k = (k.float() * cos + rotate_half(k.float()) * sin).to(dtype)
            k = torch.cat([past[2 * i].to(dtype), k], dim=2)
            v = torch.cat([past[2 * i + 1].to(dtype), v], dim=2)
            presents += [k, v]
            groups = self.heads // self.kv_heads
            kk = k if groups == 1 else k.repeat_interleave(groups, dim=1)
            vv = v if groups == 1 else v.repeat_interleave(groups, dim=1)
            out = F.scaled_dot_product_attention(q, kk, vv, attn_mask=causal)
            hidden = hidden + attn.o_proj(out.transpose(1, 2).reshape(b, t, -1))
            hidden = hidden + mlp(layer.post_attention_layernorm(hidden))
        last = self.final_norm(hidden[:, -1])
        return (self.lm_head(last).float(), *presents)


class TextEmbeddings(nn.Module):
    """input_ids [1, T] -> inputs_embeds [1, T, D]."""

    def __init__(self, embed: nn.Module):
        super().__init__()
        self.embed = embed

    def forward(self, input_ids):
        return self.embed(input_ids)


# --------------------------------------------------------------------------- #
# conversion
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Part:
    name: str
    module: nn.Module
    inputs: dict[str, tuple[torch.Tensor, tuple[int, ...]]]  # name -> (example, dims; -1 is dynamic)
    outputs: tuple[str, ...]
    sixteen_bit: bool = True  # traced at the checkpoint's 16-bit dtype through OpenVINO's patch
    int4: bool = False  # the part int4 applies to; every other part is int8 under int4
    states: dict[str, str] | None = None  # input -> output pairs made model state after conversion
    extensions: tuple = ()  # conversion extensions: folded attention (vision), expert matmuls (language)


def free_routed_experts(model) -> None:
    """Drop the checkpoint's per-expert modules once `Experts` holds them stacked (about 2 GB)."""
    for layer in model.model.layers:
        if hasattr(layer.mlp, "gate"):
            layer.mlp.experts = nn.ModuleList()
    gc.collect()


def kv_names(layers: int) -> tuple[list[str], list[str]]:
    past = [f"past_key_values.{i}.{kind}" for i in range(layers) for kind in ("key", "value")]
    present = [f"present.{i}.{kind}" for i in range(layers) for kind in ("key", "value")]
    return past, present


def parts(model, image_size: int) -> list[Part]:
    """The exported parts of a loaded UnlimitedSVGForCausalLM, with example inputs for tracing."""
    body = model.model
    hidden = model.config.hidden_size
    language = LanguageModel(model)
    layers = len(language.layers)
    past, present = kv_names(layers)
    language_inputs = {"inputs_embeds": (torch.randn(1, 3, hidden), (1, -1, hidden)),
                       "position_ids": (torch.arange(4, 7)[None], (1, -1))}
    for name in past:
        language_inputs[name] = (torch.randn(1, language.kv_heads, 4, language.head_dim),
                                 (1, language.kv_heads, -1, language.head_dim))
    vision = VisionEmbeddings(body, image_size)
    return [
        Part("vision_embeddings", vision,
             {"pixel_values": (torch.randn(1, 3, image_size, image_size), (1, 3, image_size, image_size))},
             ("last_hidden_state",), sixteen_bit=False,
             extensions=tuple(folded_attention_extensions(vision.scale))),
        Part("text_embeddings", TextEmbeddings(body.embed_tokens),
             {"input_ids": (torch.randint(0, 1000, (1, 5)), (1, -1))}, ("inputs_embeds",)),
        Part("language", language, language_inputs, ("logits", *present), int4=True,
             states=dict(zip(past, present)), extensions=tuple(expert_matmul_extensions())),
    ]


def convert(part: Part):
    """`part` as an OpenVINO model: named inputs and outputs, its KV cache made state."""
    import openvino as ov

    # positional: the language model takes its cache as *past; inputs are named after conversion
    example = tuple(value for value, _ in part.inputs.values())
    types = {torch.int64: ov.Type.i64, torch.float32: ov.Type.f32}
    shapes = [(ov.PartialShape(list(dims)), types[value.dtype]) for value, dims in part.inputs.values()]
    module = part.module.eval()
    if part.sixteen_bit:
        from openvino.frontend.pytorch import patch_model

        getattr(patch_model, "__make_16bit_traceable")(module)
    try:
        with torch.no_grad():
            ov_model = ov.convert_model(module, example_input=example, input=shapes,
                                        extension=list(part.extensions) or None)
    finally:
        if part.sixteen_bit:
            patch_model.unpatch_model(module, "_openvino_module_extension_patch_orig_forward")
    for model_input, name in zip(ov_model.inputs, part.inputs):
        model_input.get_tensor().set_names({name})
    for output, name in zip(ov_model.outputs, part.outputs):
        output.get_tensor().set_names({name})
    if part.states:
        from openvino._offline_transformations import apply_make_stateful_transformation

        apply_make_stateful_transformation(ov_model, part.states)
    return ov_model


# The MoE routers' f32 linear (MoE.forward): top-6 of 64 experts per token, left uncompressed so int8/int4 does not
# change which experts run (64 x 1280 weights per layer).
ROUTER_MATMULS = r"__module\.mlps\.\d+/aten::linear/MatMul"


def compress(ov_model, weight_format: str, int4: bool, group_size: int, ratio: float, sym: bool):
    """Weights at `weight_format`: fp16 is applied on save; int8 is asymmetric per channel; int4 (data-free) applies
    to the language model, with NNCF's int8 backup for its LM head, and every other part is int8. The MoE routers
    keep their precision."""
    if weight_format == "fp16":
        return ov_model
    import nncf

    keep = nncf.IgnoredScope(patterns=[ROUTER_MATMULS], validate=False)
    if weight_format == "int4" and int4:
        mode = nncf.CompressWeightsMode.INT4_SYM if sym else nncf.CompressWeightsMode.INT4_ASYM
        return nncf.compress_weights(ov_model, mode=mode, group_size=group_size, ratio=ratio, ignored_scope=keep)
    return nncf.compress_weights(ov_model, mode=nncf.CompressWeightsMode.INT8_ASYM, ignored_scope=keep)


def load(model_id: str, revision: str | None, trust_remote_code: bool):
    """The checkpoint's UnlimitedSVGForCausalLM in bf16, eager attention, on CPU."""
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    if "UnlimitedSVGForCausalLM" not in (getattr(config, "architectures", None) or []):
        raise ValueError(f"{model_id} is not an Unlimited-SVG checkpoint (architectures: "
                         f"{getattr(config, 'architectures', None)})")
    if getattr(config, "use_mla", False):
        raise ValueError(f"{model_id} uses multi-head latent attention, which this export does not cover")
    _accept_unlabelled_safetensors()
    model = AutoModel.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code,
                                      torch_dtype=torch.bfloat16, attn_implementation="eager",
                                      use_safetensors=True).eval()
    return model, config


def _accept_unlabelled_safetensors() -> None:
    """The published safetensors file has no __metadata__ header, which transformers 4.46 requires: report the "pt"
    format it would have carried (the tensors are read as they are)."""
    from transformers import modeling_utils

    original = modeling_utils.safe_open
    if getattr(original, "_openarc_patched", False):
        return

    class SafeOpen:
        _openarc_patched = True

        def __init__(self, *args, **kwargs):
            self._file = original(*args, **kwargs)

        def __enter__(self):
            self._inner = self._file.__enter__()
            return self

        def __exit__(self, *exc):
            return self._file.__exit__(*exc)

        def metadata(self):
            return self._inner.metadata() or {"format": "pt"}

        def __getattr__(self, name):
            return getattr(self._inner, name)

    modeling_utils.safe_open = SafeOpen


def copy_checkpoint_files(model_id: str, revision: str | None, output: Path) -> list[str]:
    from huggingface_hub import snapshot_download

    source = Path(model_id) if Path(model_id).is_dir() else Path(
        snapshot_download(model_id, revision=revision, allow_patterns=list(CHECKPOINT_FILES)))
    copied = []
    for name in CHECKPOINT_FILES:
        if (source / name).is_file():
            shutil.copy2(source / name, output / name)
            copied.append(name)
    missing = {"config.json", "tokenizer.json", "tokenizer_config.json"} - set(copied)
    if missing:
        raise FileNotFoundError(f"{model_id} has no {', '.join(sorted(missing))}")
    return copied


def manifest_constants(model_id: str, revision: str | None, config, image_size: int) -> dict:
    """What the engine needs to build inputs, read from the checkpoint rather than assumed."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision)
    image_token_id = tokenizer.convert_tokens_to_ids(IMAGE_TOKEN)
    if image_token_id is None or image_token_id == tokenizer.unk_token_id:
        raise ValueError(f"the tokenizer has no {IMAGE_TOKEN} token")
    side = image_size // 64  # patch 16, then SAM's two stride-2 convolutions
    return {
        "image_size": image_size,
        "image_mean": list(IMAGE_MEAN),
        "image_std": list(IMAGE_STD),
        "pad_color": list(PAD_COLOR),
        "image_token": IMAGE_TOKEN,
        "image_token_id": image_token_id,
        "image_tokens": side * (side + 1) + 1,
        "bos_token_id": tokenizer.bos_token_id,
        "eos_token_id": tokenizer.eos_token_id,
        "prompt": PROMPT,
        "max_position_embeddings": config.max_position_embeddings,
        "num_hidden_layers": config.num_hidden_layers,
    }


def export(model_id: str, output: Path, weight_format: str = "int8", revision: str | None = None,
           trust_remote_code: bool = False, group_size: int = 64, ratio: float = 1.0, sym: bool = False,
           image_size: int = IMAGE_SIZE) -> dict:
    import openvino as ov

    if weight_format not in WEIGHT_FORMATS:
        raise ValueError(f"weight_format is one of {WEIGHT_FORMATS}, not {weight_format!r}")
    if image_size % 64:
        raise ValueError(f"image_size must be a multiple of 64, not {image_size}")
    output.mkdir(parents=True, exist_ok=True)
    model, config = load(model_id, revision, trust_remote_code)
    constants = manifest_constants(model_id, revision, config, image_size)
    exported = []
    pending = parts(model, image_size)
    free_routed_experts(model)
    # the language model first, each part released once saved: its expert stacks are most of the peak
    pending.sort(key=lambda part: part.name != "language")
    while pending:
        part = pending.pop(0)
        logger.info("converting %s", part.name)
        if not part.sixteen_bit:  # traced in f32: a copy, the checkpoint stays bf16
            part = Part(part.name, copy.deepcopy(part.module).float(), part.inputs, part.outputs,
                        part.sixteen_bit, part.int4, part.states, part.extensions)
        ov_model = convert(part)
        ov_model = compress(ov_model, weight_format, part.int4, group_size, ratio, sym)
        ov.save_model(ov_model, output / f"openvino_{part.name}_model.xml", compress_to_fp16=weight_format == "fp16")
        exported.append(part.name)
        del ov_model, part
        gc.collect()
    del model
    gc.collect()
    copied = copy_checkpoint_files(model_id, revision, output)
    manifest = {
        "source": model_id,
        "revision": revision or getattr(config, "_commit_hash", None),
        "model_type": config.model_type,
        "weight_format": weight_format,
        "int4": {"group_size": group_size, "ratio": ratio, "sym": sym} if weight_format == "int4" else None,
        "parts": exported,
        "files": copied,
        "openvino": ov.get_version(),
        **constants,
    }
    (output / MANIFEST).write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="Hub id (baidu/Unlimited-SVG) or a local checkpoint folder")
    parser.add_argument("--output", required=True, type=Path, help="the folder to write the IRs and files to")
    parser.add_argument("--weight-format", choices=WEIGHT_FORMATS, default="int8")
    parser.add_argument("--revision", default=None, help="the checkpoint revision (a branch, tag or commit)")
    parser.add_argument("--group-size", type=int, default=64, help="int4: weights a scale covers")
    parser.add_argument("--ratio", type=float, default=1.0, help="int4: share of the language model's layers at int4")
    parser.add_argument("--sym", action="store_true", help="int4: symmetric instead of asymmetric")
    parser.add_argument("--image-size", type=int, default=IMAGE_SIZE,
                        help="the global view's side; the model card's inference uses 2048")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="required: Unlimited-SVG loads with its own model code")
    args = parser.parse_args(argv)
    if not args.trust_remote_code:
        parser.error("Unlimited-SVG loads with its own model code: pass --trust-remote-code to allow it")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    manifest = export(args.model, args.output, args.weight_format, args.revision, args.trust_remote_code,
                      args.group_size, args.ratio, args.sym, args.image_size)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
