"""Shared helpers for the d1 (System One) tests: test data, goldens, and the checkpoint files they need.

The goldens (`tests/data/d1/golden_*.json`) are d1's own reference outputs, written by `make_golden.py` at pinned
checkpoint revisions. Tests that need a checkpoint's tokenizer and configs find them in an export folder
(`TEST_MODEL_PATH/<name>-fp16`, as `src.engine.openvino.d1.export` writes it), else in the Hugging Face cache at the
pinned revision, downloading the small files (no weights); without either they skip.
"""

from __future__ import annotations

import base64
import json
import mimetypes
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import pytest

DATA = Path(__file__).parents[1] / "data" / "d1"
MODELS = {"d1-2B": "LiquidAI/d1-2B", "d1-Omni-2B": "LiquidAI/d1-Omni-2B"}
CHECKPOINT_FILES = ("config.json", "tokenizer.json", "tokenizer_config.json", "processor_config.json",
                    "calibration.json")


@lru_cache(maxsize=None)
def golden(name: str) -> dict:
    """`golden_<name>.json`: a model's (d1-2B, d1-Omni-2B) or `parsing`."""
    return json.loads((DATA / f"golden_{name}.json").read_text())


def data_url(ref: str) -> str:
    """`@<file>` (relative to tests/data/d1) as a data URL."""
    path = (DATA / ref[1:]).resolve()
    kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
    return f"data:{kind};base64,{base64.b64encode(path.read_bytes()).decode()}"


def materialize(value: Any) -> Any:
    """A golden request with every `@<file>` replaced by its data URL."""
    if isinstance(value, str) and value.startswith("@"):
        return data_url(value)
    if isinstance(value, dict):
        return {k: materialize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [materialize(v) for v in value]
    return value


@lru_cache(maxsize=None)
def checkpoint_dir(name: str) -> Path | None:
    """A folder holding `name`'s tokenizer and configs at the golden revision, or None."""
    root = os.getenv("TEST_MODEL_PATH")
    if root:
        for fmt in ("fp16", "int8", "int4"):
            folder = Path(root) / f"{name}-{fmt}"
            if all((folder / f).exists() for f in CHECKPOINT_FILES):
                return folder
    try:
        from huggingface_hub import hf_hub_download

        paths = [hf_hub_download(MODELS[name], f, revision=golden(name)["revision"]) for f in CHECKPOINT_FILES]
    except Exception:
        return None
    return Path(paths[0]).parent


def require_checkpoint(name: str) -> Path:
    folder = checkpoint_dir(name)
    if folder is None:
        pytest.skip(f"{name}'s tokenizer and configs are not available (set TEST_MODEL_PATH or allow Hub access)")
    return folder
