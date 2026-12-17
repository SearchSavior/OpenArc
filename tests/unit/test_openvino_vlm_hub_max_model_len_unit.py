"""The default ``max_model_len`` of every released checkpoint, derived from its own ``config.json`` (vLLM's rules:
the smallest length key of the language-model config, times a RoPE factor that extends it).

The expectations are the vendors' advertised context lengths; a config change upstream or a change to the derivation
shows here by name.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))

from vlm_hub import RELEASED, released_dir  # noqa: E402

from src.engine.openvino.vlm.kv_cache import derive_max_model_len  # noqa: E402

MAX_MODEL_LEN = {
    "Qwen3VLForConditionalGeneration": 262_144,
    "Qwen3_5ForConditionalGeneration": 262_144,
    "Qwen3_5MoeForConditionalGeneration": 262_144,
    "Qwen4ExpForConditionalGeneration": 262_144,
    "Qwen4MoeForConditionalGeneration": 1_048_576,
    "Gemma4ForConditionalGeneration": 131_072,
    "Gemma4ForConditionalGeneration-31B": 262_144,
    "Gemma4ForConditionalGeneration-MoE": 262_144,
    "Gemma4UnifiedForConditionalGeneration": 262_144,
    "MuseGlimmerForConditionalGeneration": 131_072,
    "MiniCPMV4_7ForConditionalGeneration": 262_144,
    "Lfm3VlForConditionalGeneration": 128_000,
    "Lfm3OmniForConditionalGeneration": 128_000,
}


def test_every_released_checkpoint_has_an_expectation():
    assert set(MAX_MODEL_LEN) == set(RELEASED)


@pytest.mark.parametrize("name", sorted(MAX_MODEL_LEN))
def test_released_max_model_len(name):
    config = json.loads((released_dir(name) / "config.json").read_text(encoding="utf-8"))
    assert derive_max_model_len(config) == MAX_MODEL_LEN[name]
