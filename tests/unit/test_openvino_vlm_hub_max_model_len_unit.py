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
    "qwen3_vl": 262_144,
    "qwen3_5": 262_144,
    "qwen3_5_moe": 262_144,
    "qwen4_exp": 262_144,
    "qwen4_moe": 1_048_576,
    "gemma4": 131_072,
    "gemma4_unified": 262_144,
    "muse_glimmer": 131_072,
    "minicpmv": 32_768,
    "minicpmo": 32_768,
    "minicpmv4_5": 40_960,
    "minicpmv4_6": 262_144,
    "minicpmv4_6_thinking": 262_144,
    "minicpm_ocr": 262_144,
    "minicpmv4_7": 262_144,
    "lfm3_vl": 128_000,
    "lfm3_omni": 128_000,
}


def test_every_released_checkpoint_has_an_expectation():
    assert set(MAX_MODEL_LEN) == set(RELEASED)


@pytest.mark.parametrize("name", sorted(MAX_MODEL_LEN))
def test_released_max_model_len(name):
    config = json.loads((released_dir(name) / "config.json").read_text(encoding="utf-8"))
    assert derive_max_model_len(config) == MAX_MODEL_LEN[name]
