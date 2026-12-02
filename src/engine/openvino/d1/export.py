"""Export a Liquid AI d1 decision model (LiquidAI/d1-2B, LiquidAI/d1-Omni-2B) to OpenVINO IR for OpenArc.

The export loads the checkpoint with its own remote code, so it runs in an environment that code supports
(transformers 5.20); serving needs none of it. Without changing the project environment:

    uv run --with "transformers==5.20.0" python -m src.engine.openvino.d1.export \\
        --model LiquidAI/d1-2B --output models/d1-2B-int8 --weight-format int8 --trust-remote-code

The output folder holds one IR per part and the checkpoint files the engine reads:

- openvino_text_embeddings_model.xml   input_ids [B, T] -> inputs_embeds [B, T, D]
- openvino_language_model.xml          one stateless pass under d1's "set" attention, on PagedAttention (`LanguageModel`)
- openvino_vision_embeddings_model.xml pixel_values [N, H, W, P] (raster patches) -> [N, H*W/4, D]
- openvino_audio_encoder_model.xml     input_features [1, 128, F] -> [1, ceil(F/8), D] (d1-Omni only)
- config.json, tokenizer.json, tokenizer_config.json, processor_config.json, calibration.json, LICENSE,
  openarc_d1.json (what was exported, and how)

The traced forwards are written for export: positions and RoPE tables are built in the graph and no branch depends
on a cache. The language model's attention layers are OpenVINO's PagedAttentionExtension, the op OpenVINO GenAI serves
LLMs with, under layouts the engine builds (`paged.py`): no dense mask, and attention memory linear in the tokens. The
vision and audio forwards follow the LFM3 patchers of optimum-intel (Apache 2.0).
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import shutil
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from src.engine.openvino.d1 import paged

logger = logging.getLogger(__name__)

# the checkpoint files the engine reads besides the IRs
CHECKPOINT_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "processor_config.json",
                    "calibration.json", "chat_template.jinja", "LICENSE")
WEIGHT_FORMATS = ("fp16", "int8", "int4")
# PagedAttention's cache block, for the example inputs only: the plugin sets the compiled cache's own
BLOCK_SIZE = 32
# fp16 masks: a large negative that stays finite in f16, so a row with every key masked gives no NaN
MASKED = torch.finfo(torch.float16).min


# --------------------------------------------------------------------------- #
# language model: one stateless pass under d1's set attention
# --------------------------------------------------------------------------- #


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def repeat_kv(x: torch.Tensor, groups: int) -> torch.Tensor:
    """(B, Hkv, T, D) -> (B, Hkv * groups, T, D)."""
    if groups == 1:
        return x
    b, h, t, d = x.shape
    return x[:, :, None].expand(b, h, groups, t, d).reshape(b, h * groups, t, d)


def rope_frequencies(text_config) -> dict[str, torch.Tensor]:
    """Each attention layer type's inverse frequencies over the head dim's halves, zero past the rotated share
    (partial rotary): computed in python so they are constants of the graph (theta**x overflows f16 on GPU)."""
    head_dim = text_config.head_dim
    out = {}
    for layer_type, params in text_config.rope_parameters.items():
        if params.get("rope_type", "default") != "default":
            raise ValueError(f"only default RoPE is supported, {layer_type} has {params['rope_type']}")
        pairs = int(params.get("partial_rotary_factor", 1.0) * head_dim) // 2
        freq = 1.0 / (params["rope_theta"] ** (torch.arange(0, 2 * pairs, 2, dtype=torch.int64).float() / head_dim))
        out[layer_type] = torch.cat([freq, torch.zeros(head_dim // 2 - pairs)])
    return out


def short_conv(conv_module: nn.Module, hidden: torch.Tensor, row_ids: torch.Tensor) -> torch.Tensor:
    """LFM3's gated short convolution, causal within each packed row: a tap that reaches back into the row before
    reads nothing (as LFM3's `seq_idx` packing does), so rows run side by side with no padding between them."""
    b_gate, c_gate, x = conv_module.in_proj(hidden).transpose(-1, -2).chunk(3, dim=-2)
    conv = conv_module.conv
    weight, bias = (conv.weight, conv.bias) if isinstance(conv, nn.Conv1d) else (conv, None)
    gated = b_gate * x  # [B, C, T]
    weight = weight.to(gated.dtype).reshape(weight.shape[0], weight.shape[-1])  # [C, L], the last tap the token's own
    taps = weight.shape[-1]
    out = gated * weight[:, taps - 1:]
    for back in range(1, taps):
        earlier = F.pad(gated, (back, 0))[..., :-back]
        same_row = row_ids == F.pad(row_ids, (back, 0), value=-1)[..., :-back]
        out = out + earlier * same_row[:, None].to(gated.dtype) * weight[:, taps - 1 - back:taps - back]
    if bias is not None:
        out = out + bias.to(gated.dtype)[:, None]
    return conv_module.out_proj((c_gate * out).transpose(-1, -2).contiguous())


class PagedAttention(nn.Module):
    """Where the converter puts OpenVINO's PagedAttentionExtension (`paged.paged_attention`): query, key, value
    [N, heads * head_dim] packed in a layout's token order, the shared cache, then the layout's `paged.CONTROL` inputs
    (and, for set attention, its token types). Tracing only needs its output's shape."""

    op = ""  # the custom op the converter maps

    def forward(self, query, key, value, key_cache, value_cache, *layout):
        return torch.zeros_like(query)


class SetAttention(PagedAttention):
    op = "D1SetAttention"


class WindowAttention(PagedAttention):
    op = "D1WindowAttention"


def paged_extensions(text_config) -> list:
    """The conversion of `SetAttention` and `WindowAttention` to PagedAttention stand-ins (`paged.D1PagedAttention`)."""
    from openvino.frontend.pytorch import ConversionExtension, ModuleExtension

    def converter(sliding_window: int):
        def convert(context):
            q, k, v, key_cache, value_cache, *rest = [context.get_input(i) for i in range(context.get_input_size())]
            controls = dict(zip(paged.CONTROL, rest))
            token_types = rest[len(paged.CONTROL)] if len(rest) > len(paged.CONTROL) else None
            return [paged.paged_attention(q, k, v, key_cache, value_cache, controls, token_types,
                                          head_dim=text_config.head_dim, sliding_window=sliding_window)]
        return convert

    return [ModuleExtension(SetAttention, SetAttention.op), ModuleExtension(WindowAttention, WindowAttention.op),
            ConversionExtension(SetAttention.op, converter(0)),
            ConversionExtension(WindowAttention.op, converter(text_config.sliding_window))]


def attention(attn: nn.Module, op: PagedAttention, hidden: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
              cache: tuple, layout: dict, heads: int, head_dim: int) -> torch.Tensor:
    """LFM3 attention on PagedAttention: q/k norms, RoPE in f32 at each token's place in its row, the packed tokens
    gathered into the layout's order and the outputs scattered back, a per-head sigmoid gate on the output."""
    b, t, _ = hidden.shape
    query = attn.q_norm(attn.q_proj(hidden).view(b, t, -1, head_dim))
    key = attn.k_norm(attn.k_proj(hidden).view(b, t, -1, head_dim))
    value = attn.v_proj(hidden)
    dtype = query.dtype
    query = (query.float() * cos + rotate_half(query.float()) * sin).to(dtype)
    key = (key.float() * cos + rotate_half(key.float()) * sin).to(dtype)

    def packed(x):
        return x.reshape(b * t, -1).index_select(0, layout["gather"])

    out = op(packed(query), packed(key), packed(value), *cache, *layout["controls"])
    out = out.index_select(0, layout["scatter"]).view(b, t, heads, head_dim)
    gate = torch.sigmoid(attn.gate_proj(hidden)).view(b, t, heads, 1)
    return attn.o_proj((out * gate).reshape(b, t, heads * head_dim))


class LanguageModel(nn.Module):
    """d1's language model over packed rows, `[state][q1]..[qN]` each, side by side in one sequence, in one pass.

    - full-attention layers: d1's "set" attention on PagedAttention under the `set` layout (`paged.layouts`): a state
      token sees the state and every question, a question token the state and its own question, both ways.
    - sliding-attention layers: causal within the window, on PagedAttention under the `window` layout.
    - conv layers: causal within each row.

    Inputs: inputs_embeds [B, T, D] (media features merged in; the engine packs every row into B = 1), row_ids [B, T]
    (each token's row), position_ids [B, T] (each token's place in its row), slot_index [S] (flat indices of the
    answer slots), key_cache and value_cache (PagedAttention's, scratch every layer writes and reads within the pass),
    and each layout's inputs (`paged.Layout.inputs`), `set_*` and `window_*`, the window layout without token types.
    Outputs: logits [S, V], the LM head at the answer slots only; last_hidden_state [B, T, D], the final hidden states
    the pointer reads of text, number and date answers score."""

    def __init__(self, language_model: nn.Module, lm_head: nn.Module, text_config):
        super().__init__()
        self.layers = language_model.layers
        self.final_norm = language_model.embedding_norm
        self.lm_head = lm_head
        self.layer_types = list(text_config.layer_types)
        self.heads, self.head_dim = text_config.num_attention_heads, text_config.head_dim
        self.inv_freq = rope_frequencies(text_config)
        self.paged = nn.ModuleDict({"full_attention": SetAttention(), "sliding_attention": WindowAttention()})

    def forward(self, inputs_embeds, row_ids, position_ids, slot_index, key_cache, value_cache,
                set_gather, set_scatter, set_past_lens, set_subsequence_begins, set_block_indices,
                set_block_indices_begins, set_max_context_len, set_token_type_ids,
                window_gather, window_scatter, window_past_lens, window_subsequence_begins, window_block_indices,
                window_block_indices_begins, window_max_context_len):
        b, t, hidden_size = inputs_embeds.shape
        layouts = {
            "full_attention": {"gather": set_gather, "scatter": set_scatter,
                               "controls": (set_past_lens, set_subsequence_begins, set_block_indices,
                                            set_block_indices_begins, set_max_context_len, set_token_type_ids)},
            "sliding_attention": {"gather": window_gather, "scatter": window_scatter,
                                  "controls": (window_past_lens, window_subsequence_begins, window_block_indices,
                                               window_block_indices_begins, window_max_context_len)}}
        rope = {}
        for layer_type, inv_freq in self.inv_freq.items():
            freqs = position_ids[:, :, None].float() * inv_freq[None, None, :]
            emb = torch.cat((freqs, freqs), dim=-1)
            rope[layer_type] = (emb.cos()[:, :, None], emb.sin()[:, :, None])  # [B, T, 1, head_dim]

        hidden = inputs_embeds
        for layer, layer_type in zip(self.layers, self.layer_types):
            operator_input = layer.operator_norm(hidden)
            if layer_type == "conv":
                out = short_conv(layer.conv, operator_input, row_ids)
            else:
                cos, sin = rope[layer_type]
                out = attention(layer.self_attn, self.paged[layer_type], operator_input, cos, sin,
                                (key_cache, value_cache), layouts[layer_type], self.heads, self.head_dim)
            if hasattr(layer, "post_operator_norm"):
                out = layer.post_operator_norm(out)
            hidden = hidden + out
            ffn = layer.feed_forward(layer.ffn_norm(hidden))
            if hasattr(layer, "post_ffn_norm"):
                ffn = layer.post_ffn_norm(ffn)
            hidden = hidden + ffn
        hidden = self.final_norm(hidden)
        logits = self.lm_head(hidden.reshape(-1, hidden_size)[slot_index])  # a module call: 16-bit weights apply
        return logits, hidden


class TextEmbeddings(nn.Module):
    """input_ids [B, T] -> inputs_embeds [B, T, D]. The embedding is called positionally: its 16-bit tracing patch
    takes no keywords."""

    def __init__(self, embed: nn.Module):
        super().__init__()
        self.embed = embed

    def forward(self, input_ids):
        return self.embed(input_ids)


# --------------------------------------------------------------------------- #
# vision tower + projector, and the omni's audio encoder + projector
# --------------------------------------------------------------------------- #


class VisionEmbeddings(nn.Module):
    """The vision tower and projector over equal-size pictures in raster patch order: pixel_values [N, H, W, P],
    P = 3 * temporal_patch * patch * patch, to [N, H * W / merge**2, D]. A video runs as its frame groups. 2D RoPE from
    one MatMul of constants (the form the GPU plugin keeps in f32)."""

    def __init__(self, tower: nn.Module, projector: nn.Module):
        super().__init__()
        self.tower, self.projector = tower, projector
        self.merge = getattr(projector, "spatial_merge_size", None) or projector.downsample_factor
        self.theta = tower.config.rope_parameters["rope_theta"]

    def forward(self, pixel_values):
        tower, projector, merge = self.tower, self.projector, self.merge
        n, height, width, patch_dim = pixel_values.shape
        hidden = pixel_values.reshape(n, height * width, patch_dim).to(tower.patchifier.weight.dtype)
        hidden = tower.embedding_norm(tower.patchifier(hidden))
        first_attn = next(layer.self_attn for layer in tower.layers if hasattr(layer, "self_attn"))
        head_dim = first_attn.head_dim
        quarter = head_dim // 4
        freq = [self.theta ** (-(2.0 * i) / (head_dim // 2)) for i in range(quarter)]
        freq_matrix = torch.tensor([freq + [0.0] * quarter, [0.0] * quarter + freq], dtype=torch.float32)
        patch_ids = torch.arange(height * width)
        rows_cols = torch.stack((torch.div(patch_ids, width, rounding_mode="floor"), patch_ids % width), dim=-1)
        angles = rows_cols[None].expand(n, -1, -1).float() @ freq_matrix[None].expand(n, -1, -1)
        angles = torch.cat((angles, angles), dim=-1)
        cos, sin = angles.cos().unsqueeze(2).to(hidden.dtype), angles.sin().unsqueeze(2).to(hidden.dtype)
        for layer in tower.layers:
            operator_input = layer.operator_norm(hidden)
            if hasattr(layer, "self_attn"):
                hidden = hidden + self._attention(layer.self_attn, operator_input, cos, sin)
            else:
                hidden = hidden + self._conv(layer.conv, operator_input, height, width)
            hidden = hidden + layer.feed_forward(layer.ffn_norm(hidden))
        hidden = projector.layer_norm(hidden)
        size = hidden.shape[-1]
        hidden = hidden.view(n, height // merge, merge, width // merge, merge, size)
        hidden = hidden.permute(0, 1, 3, 2, 4, 5).reshape(n, -1, merge * merge * size)
        hidden = projector.linear_1(hidden)
        hidden = projector.act(hidden) if hasattr(projector, "act") else F.gelu(hidden)
        return projector.linear_2(hidden)

    @staticmethod
    def _attention(attn, hidden, cos, sin):
        n, patches, _ = hidden.shape
        head_dim = attn.head_dim
        query = attn.q_layernorm(attn.q_proj(hidden).view(n, patches, -1, head_dim))
        key = attn.k_layernorm(attn.k_proj(hidden).view(n, patches, -1, head_dim))
        value = attn.v_proj(hidden).view(n, patches, -1, head_dim)
        query = query * cos + rotate_half(query) * sin
        key = key * cos + rotate_half(key) * sin
        groups = attn.num_heads // attn.num_key_value_heads
        out = F.scaled_dot_product_attention(query.transpose(1, 2), repeat_kv(key.transpose(1, 2), groups),
                                             repeat_kv(value.transpose(1, 2), groups))
        return attn.out_proj(out.transpose(1, 2).reshape(n, patches, -1))

    @staticmethod
    def _conv(conv, hidden, height, width):
        n, patches, size = hidden.shape
        first, middle, third = conv.in_proj(hidden).chunk(3, dim=-1)
        gated = (first * third).transpose(1, 2).reshape(n, size, height, width)
        if isinstance(conv.spatial_conv, nn.Conv2d):
            out = conv.spatial_conv(gated)
        else:
            out = F.conv2d(gated, conv.spatial_conv, padding=1, groups=size)
        return conv.out_proj(middle * out.reshape(n, size, patches).transpose(1, 2))


class AudioEncoder(nn.Module):
    """d1-Omni's speech encoder and projector for one unpadded clip: input_features [1, 128, F] (log-mel) to
    [1, ceil(F / 8), D]. Its attention layers are causal within `sliding_window`, built in the graph."""

    def __init__(self, encoder: nn.Module, projector: nn.Module):
        super().__init__()
        self.encoder, self.projector = encoder, projector

    def forward(self, input_features):
        encoder, lfm = self.encoder, self.encoder.lfm
        hidden = encoder.downsample(input_features.to(encoder.downsample.conv_in.weight.dtype)).transpose(1, 2)
        positions = torch.arange(hidden.shape[1])
        distance = positions[:, None] - positions[None, :]
        allowed = (distance >= 0) & (distance < encoder.config.sliding_window)
        mask = torch.zeros_like(allowed, dtype=hidden.dtype).masked_fill(~allowed, MASKED)[None, None]
        position_ids = positions.unsqueeze(0)
        position_embeddings = lfm.rotary_emb(hidden, position_ids)
        for layer in lfm.layers:
            hidden = layer(hidden, position_embeddings=position_embeddings,
                           attention_mask=mask if layer.is_attention_layer else None, position_ids=position_ids,
                           past_key_values=None)
        return self.projector(lfm.embedding_norm(hidden))


# --------------------------------------------------------------------------- #
# conversion
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Part:
    name: str
    module: nn.Module
    inputs: dict[str, tuple[torch.Tensor, tuple[int, ...]]]  # name -> (example, dynamic dims as -1)
    outputs: tuple[str, ...]
    int4: bool = False  # the part int4 applies to; every other part is int8 under int4
    extensions: tuple = ()  # conversion extensions: the language model's PagedAttention


def parts(model, config) -> list[Part]:
    """The parts of a loaded D1Model, each with example inputs for tracing."""
    text = config.text_config
    body = model.model
    hidden = text.hidden_size
    # two packed rows, one state and two questions each
    rows = [(0, 14, 6, [-1] * 6 + [1] * 4 + [2] * 4), (14, 16, 8, [-1] * 8 + [1] * 4 + [2] * 4)]
    row_ids = torch.tensor([[r for r, (_, length, _, _) in enumerate(rows) for _ in range(length)]])
    position_ids = torch.tensor([[i for _, length, _, _ in rows for i in range(length)]])
    cache = torch.zeros(4, text.num_key_value_heads, BLOCK_SIZE, text.head_dim)
    language_inputs = {"inputs_embeds": (torch.randn(1, 30, hidden), (-1, -1, hidden)),
                       "row_ids": (row_ids, (-1, -1)), "position_ids": (position_ids, (-1, -1)),
                       "slot_index": (torch.tensor([9, 13, 25, 29]), (-1,)),
                       "key_cache": (cache, (-1, -1, -1, -1)), "value_cache": (cache, (-1, -1, -1, -1))}
    for kind, layout in paged.layouts(rows, BLOCK_SIZE).items():
        for name, value in layout.inputs(30).items():
            if kind == "window" and name == "token_type_ids":
                continue
            language_inputs[f"{kind}_{name}"] = (torch.from_numpy(value), (-1,) * value.ndim)
    out = [
        Part("text_embeddings", TextEmbeddings(model.get_input_embeddings()),
             {"input_ids": (torch.randint(0, 1000, (1, 30)), (-1, -1))}, ("inputs_embeds",)),
        Part("language", LanguageModel(body.language_model, model.lm_head, text), language_inputs,
             ("logits", "last_hidden_state"), int4=True, extensions=tuple(paged_extensions(text))),
    ]
    vision = config.vision_config
    patch_dim = 3 * vision.temporal_patch_size * vision.patch_size**2
    out.append(Part("vision_embeddings", VisionEmbeddings(body.vision_tower, body.multi_modal_projector),
                    {"pixel_values": (torch.randn(1, 8, 12, patch_dim), (-1, -1, -1, patch_dim))},
                    ("last_hidden_state",)))
    if hasattr(body, "audio_encoder"):
        mel = config.audio_encoder_config.num_mel_bins
        out.append(Part("audio_encoder", AudioEncoder(body.audio_encoder, body.audio_projector),
                        {"input_features": (torch.randn(1, mel, 99), (1, mel, -1))}, ("last_hidden_state",)))
    return out


def convert(part: Part, sixteen_bit: bool):
    """`part` as an OpenVINO model: named, dynamically shaped inputs and named outputs."""
    import openvino as ov

    example = {name: value for name, (value, _) in part.inputs.items()}
    types = {torch.int64: ov.Type.i64, torch.int32: ov.Type.i32, torch.float32: ov.Type.f32}
    shapes = [(name, ov.PartialShape(list(dims)), types[value.dtype]) for name, (value, dims) in part.inputs.items()]
    module = part.module.eval()
    if sixteen_bit:
        from openvino.frontend.pytorch import patch_model

        getattr(patch_model, "__make_16bit_traceable")(module)
    try:
        with torch.no_grad():
            ov_model = ov.convert_model(module, example_input=example, input=shapes,
                                        extension=list(part.extensions) or None)
    finally:
        if sixteen_bit:
            patch_model.unpatch_model(module, "_openvino_module_extension_patch_orig_forward")
    for output, name in zip(ov_model.outputs, part.outputs):
        output.get_tensor().set_names({name})
    return ov_model


def compress(ov_model, weight_format: str, int4: bool, group_size: int, ratio: float, sym: bool):
    """Weights at `weight_format`: fp16 is applied on save; int8 is asymmetric per channel; int4 (data-free) applies
    to the language model, with NNCF's int8 backup for its LM head, and every other part is int8."""
    if weight_format == "fp16":
        return ov_model
    import nncf

    if weight_format == "int4" and int4:
        mode = nncf.CompressWeightsMode.INT4_SYM if sym else nncf.CompressWeightsMode.INT4_ASYM
        return nncf.compress_weights(ov_model, mode=mode, group_size=group_size, ratio=ratio)
    return nncf.compress_weights(ov_model, mode=nncf.CompressWeightsMode.INT8_ASYM)


def load(model_id: str, revision: str | None, trust_remote_code: bool, dtype: torch.dtype = torch.bfloat16):
    """The checkpoint's D1Model at `dtype`: bf16 traces through OpenVINO's 16-bit patch, fp32 as is."""
    from transformers import AutoConfig, AutoModel

    config = AutoConfig.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code)
    if getattr(config, "d1_attention", None) != "set":
        raise ValueError(f"{model_id} is not a d1 decision model with set attention (config d1_attention: "
                         f"{getattr(config, 'd1_attention', None)!r})")
    model = AutoModel.from_pretrained(model_id, revision=revision, trust_remote_code=trust_remote_code,
                                      dtype=dtype).eval()
    # `D1Model.engine` builds d1's own runner on first read and fuses the model's linears: never during the export
    model.__dict__["engine"] = None
    return model, config


def copy_checkpoint_files(model_id: str, revision: str | None, output: Path) -> list[str]:
    from huggingface_hub import snapshot_download

    source = Path(model_id) if Path(model_id).is_dir() else Path(
        snapshot_download(model_id, revision=revision, allow_patterns=list(CHECKPOINT_FILES)))
    copied = []
    for name in CHECKPOINT_FILES:
        if (source / name).is_file():
            shutil.copy2(source / name, output / name)
            copied.append(name)
    missing = {"config.json", "tokenizer.json", "calibration.json"} - set(copied)
    if missing:
        raise FileNotFoundError(f"{model_id} has no {', '.join(sorted(missing))}")
    return copied


def export(model_id: str, output: Path, weight_format: str = "int8", revision: str | None = None,
           trust_remote_code: bool = False, group_size: int = 64, ratio: float = 1.0, sym: bool = False,
           sixteen_bit: bool = True) -> dict:
    import openvino as ov

    if weight_format not in WEIGHT_FORMATS:
        raise ValueError(f"weight_format is one of {WEIGHT_FORMATS}, not {weight_format!r}")
    output.mkdir(parents=True, exist_ok=True)
    model, config = load(model_id, revision, trust_remote_code, torch.bfloat16 if sixteen_bit else torch.float32)
    exported = []
    for part in parts(model, config):
        logger.info("converting %s", part.name)
        ov_model = convert(part, sixteen_bit)
        ov_model = compress(ov_model, weight_format, part.int4, group_size, ratio, sym)
        ov.save_model(ov_model, output / f"openvino_{part.name}_model.xml", compress_to_fp16=weight_format == "fp16")
        exported.append(part.name)
        del ov_model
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
    }
    (output / "openarc_d1.json").write_text(json.dumps(manifest, indent=1))
    return manifest


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--model", required=True, help="a d1 checkpoint: Hub id (LiquidAI/d1-2B) or local folder")
    parser.add_argument("--output", required=True, type=Path, help="the folder to write the IRs and files to")
    parser.add_argument("--weight-format", choices=WEIGHT_FORMATS, default="int8")
    parser.add_argument("--revision", default=None, help="the checkpoint revision (a branch, tag or commit)")
    parser.add_argument("--group-size", type=int, default=64, help="int4: weights a scale covers")
    parser.add_argument("--ratio", type=float, default=1.0, help="int4: share of the language model's layers at int4")
    parser.add_argument("--sym", action="store_true", help="int4: symmetric instead of asymmetric")
    parser.add_argument("--fp32-trace", action="store_true",
                        help="trace in fp32 instead of 16-bit (needs about twice the memory)")
    parser.add_argument("--trust-remote-code", action="store_true",
                        help="required: d1 checkpoints load with their own model code")
    args = parser.parse_args(argv)
    if not args.trust_remote_code:
        parser.error("d1 checkpoints load with their own model code: pass --trust-remote-code to allow it")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    manifest = export(args.model, args.output, args.weight_format, args.revision, args.trust_remote_code,
                      args.group_size, args.ratio, args.sym, not args.fp32_trace)
    print(json.dumps(manifest, indent=1))


if __name__ == "__main__":
    main()
