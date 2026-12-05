"""Checkpoint access for the Qwen4-MoE graph builder: safetensors read with numpy only, and the model config.

The reader memory-maps each shard and decodes F32, F16, BF16 and integer tensors itself, so neither torch nor the
safetensors package is needed and bf16 checkpoints load without an intermediate float32 copy of the whole file.
"""

from __future__ import annotations

import json
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional

import numpy as np

_DTYPES = {
    "F64": np.float64,
    "F32": np.float32,
    "F16": np.float16,
    "BF16": np.uint16,  # decoded in _decode
    "I64": np.int64,
    "I32": np.int32,
    "I16": np.int16,
    "I8": np.int8,
    "U8": np.uint8,
    "BOOL": np.bool_,
}


@dataclass
class _Entry:
    path: Path
    dtype: str
    shape: List[int]
    begin: int
    end: int


class SafetensorsCheckpoint:
    """All tensors of a (possibly sharded) safetensors checkpoint, read lazily as numpy arrays."""

    def __init__(self, model_dir: str | Path):
        self.model_dir = Path(model_dir)
        files = sorted(self.model_dir.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"No *.safetensors files in {self.model_dir}")
        self._entries: Dict[str, _Entry] = {}
        self._maps: Dict[Path, np.memmap] = {}
        for path in files:
            with open(path, "rb") as handle:
                (header_size,) = struct.unpack("<Q", handle.read(8))
                header = json.loads(handle.read(header_size))
            data_start = 8 + header_size
            for name, info in header.items():
                if name == "__metadata__":
                    continue
                begin, end = info["data_offsets"]
                self._entries[name] = _Entry(path, info["dtype"], list(info["shape"]), data_start + begin, data_start + end)

    def __contains__(self, name: str) -> bool:
        return name in self._entries

    def keys(self) -> Iterator[str]:
        return iter(self._entries)

    def shape(self, name: str) -> List[int]:
        return list(self._entries[name].shape)

    def _map(self, path: Path) -> np.memmap:
        if path not in self._maps:
            self._maps[path] = np.memmap(path, dtype=np.uint8, mode="r")
        return self._maps[path]

    def get(self, name: str) -> np.ndarray:
        """The tensor as stored (bf16 is widened to float32)."""
        entry = self._entries.get(name)
        if entry is None:
            raise KeyError(f"{name} is not in the checkpoint at {self.model_dir}")
        if entry.dtype not in _DTYPES:
            raise TypeError(f"{name}: unsupported safetensors dtype {entry.dtype}")
        raw = self._map(entry.path)[entry.begin : entry.end]
        array = raw.view(_DTYPES[entry.dtype]).reshape(entry.shape)
        if entry.dtype == "BF16":
            array = (array.astype(np.uint32) << 16).view(np.float32)
        return array

    def get_f32(self, name: str) -> np.ndarray:
        return np.asarray(self.get(name), dtype=np.float32)

    def close(self) -> None:
        self._maps.clear()


@dataclass
class TextConfig:
    hidden_size: int
    num_hidden_layers: int
    layer_types: List[str]
    vocab_size: int
    rms_norm_eps: float
    hc_count: int
    hc_lowrank: int
    # attention
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rope_theta: float
    partial_rotary_factor: float
    mrope_section: List[int]
    indexer_n_heads: int
    indexer_kv_heads: int
    indexer_head_dim: int
    indexer_budget: int
    indexer_compress_ratio: int
    # linear attention
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_key_head_dim: int
    linear_value_head_dim: int
    linear_conv_kernel_dim: int
    output_gate_type: str
    # moe
    num_experts: int
    num_experts_per_tok: int
    moe_intermediate_size: int
    shared_expert_intermediate_size: int
    norm_topk_prob: bool
    # n-gram per-layer embeddings
    ple_layer_ids: List[int]
    ple_embed_dim: int
    ple_conv_kernel_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_ngram_vocab_size_divisible_by: int
    seed: int
    eos_token_id: int
    # multi-token prediction
    mtp_num_hidden_layers: int
    tie_word_embeddings: bool = False
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def ple_layers(self) -> List[int]:
        """Decoder layer indices that carry a PLE block (ple_layer_ids counts layers from 1)."""
        return [i for i in range(self.num_hidden_layers) if i + 1 in self.ple_layer_ids]

    @property
    def linear_layers(self) -> List[int]:
        return [i for i, t in enumerate(self.layer_types) if t == "linear_attention"]

    @property
    def attention_layers(self) -> List[int]:
        return [i for i, t in enumerate(self.layer_types) if t != "linear_attention"]


@dataclass
class VisionConfig:
    depth: int
    hidden_size: int
    num_heads: int
    intermediate_size: int
    out_hidden_size: int
    patch_size: int
    temporal_patch_size: int
    spatial_merge_size: int
    in_channels: int
    num_position_embeddings: int
    rope_theta: float
    hidden_act: str

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_heads

    @property
    def patch_dim(self) -> int:
        return self.in_channels * self.temporal_patch_size * self.patch_size * self.patch_size


@dataclass
class ModelConfig:
    text: TextConfig
    vision: Optional[VisionConfig]
    image_token_id: int
    video_token_id: int
    vision_start_token_id: int
    vision_end_token_id: int
    raw: Dict[str, Any] = field(default_factory=dict, repr=False)

    @classmethod
    def from_dir(cls, model_dir: str | Path) -> "ModelConfig":
        raw = json.loads((Path(model_dir) / "config.json").read_text(encoding="utf-8"))
        return cls.from_dict(raw)

    @classmethod
    def from_dict(cls, raw: Dict[str, Any]) -> "ModelConfig":
        if raw.get("model_type") != "qwen4_moe":
            raise ValueError(f"Expected model_type qwen4_moe, got {raw.get('model_type')!r}")
        t = raw["text_config"]
        rope = t.get("rope_parameters") or {}
        eos = t.get("eos_token_id")
        eos = eos[0] if isinstance(eos, list) else eos
        num_layers = t["num_hidden_layers"]
        layer_types = t.get("layer_types") or [
            "indexed_attention" if (i + 1) % t.get("full_attention_interval", 4) == 0 else "linear_attention"
            for i in range(num_layers)
        ]
        text = TextConfig(
            hidden_size=t["hidden_size"],
            num_hidden_layers=num_layers,
            layer_types=layer_types,
            vocab_size=t["vocab_size"],
            rms_norm_eps=t.get("rms_norm_eps", 1e-6),
            hc_count=t.get("hc_count", 1),
            hc_lowrank=t.get("hc_lowrank", 16),
            num_attention_heads=t["num_attention_heads"],
            num_key_value_heads=t["num_key_value_heads"],
            head_dim=t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"],
            rope_theta=float(rope.get("rope_theta", t.get("rope_theta", 10000.0))),
            partial_rotary_factor=float(rope.get("partial_rotary_factor", t.get("partial_rotary_factor", 1.0))),
            mrope_section=list(rope.get("mrope_section", [11, 11, 10])),
            indexer_n_heads=t.get("indexer_n_heads", 0),
            indexer_kv_heads=t.get("indexer_kv_heads", 1),
            indexer_head_dim=t.get("indexer_head_dim", 0),
            indexer_budget=t.get("indexer_budget", 0),
            indexer_compress_ratio=t.get("indexer_compress_ratio", 1),
            linear_num_key_heads=t["linear_num_key_heads"],
            linear_num_value_heads=t["linear_num_value_heads"],
            linear_key_head_dim=t["linear_key_head_dim"],
            linear_value_head_dim=t["linear_value_head_dim"],
            linear_conv_kernel_dim=t["linear_conv_kernel_dim"],
            output_gate_type=t.get("output_gate_type") or t.get("hidden_act", "silu"),
            num_experts=t["num_experts"],
            num_experts_per_tok=t["num_experts_per_tok"],
            moe_intermediate_size=t["moe_intermediate_size"],
            shared_expert_intermediate_size=t["shared_expert_intermediate_size"],
            norm_topk_prob=bool(t.get("norm_topk_prob", True)),
            ple_layer_ids=list(t.get("ple_layer_ids") or []),
            ple_embed_dim=t.get("ple_embed_dim", 0),
            ple_conv_kernel_size=t.get("ple_conv_kernel_size", 4),
            ngram_size=t.get("ngram_size", 3),
            heads_per_ngram=t.get("heads_per_ngram", 8),
            ngram_vocab_size_base=t.get("ngram_vocab_size_base", 0),
            make_ngram_vocab_size_divisible_by=t.get("make_ngram_vocab_size_divisible_by", 64),
            seed=t.get("seed", 0),
            eos_token_id=int(eos),
            mtp_num_hidden_layers=t.get("mtp_num_hidden_layers", 0),
            tie_word_embeddings=bool(raw.get("tie_word_embeddings", t.get("tie_word_embeddings", False))),
            raw=t,
        )
        vision = None
        v = raw.get("vision_config")
        if v and not raw.get("language_model_only", False):
            vision = VisionConfig(
                depth=v["depth"],
                hidden_size=v["hidden_size"],
                num_heads=v["num_heads"],
                intermediate_size=v["intermediate_size"],
                out_hidden_size=v["out_hidden_size"],
                patch_size=v["patch_size"],
                temporal_patch_size=v["temporal_patch_size"],
                spatial_merge_size=v["spatial_merge_size"],
                in_channels=v.get("in_channels", 3),
                num_position_embeddings=v["num_position_embeddings"],
                rope_theta=float((v.get("rope_parameters") or {}).get("rope_theta", 10000.0)),
                hidden_act=v.get("hidden_act", "gelu_pytorch_tanh"),
            )
        return cls(
            text=text,
            vision=vision,
            image_token_id=raw.get("image_token_id", 248056),
            video_token_id=raw.get("video_token_id", 248057),
            vision_start_token_id=raw.get("vision_start_token_id", 248053),
            vision_end_token_id=raw.get("vision_end_token_id", 248054),
            raw=raw,
        )
