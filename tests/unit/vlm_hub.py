"""Hub-fetched model files for the VLM pre/post-processing unit tests.

The preprocessors and output parsers read only a checkpoint's JSON and template files (``config.json``,
``tokenizer.json``, ``tokenizer_config.json``, processor configs, ``chat_template.jinja``). These tests download
exactly those files of the tiny checkpoints ``tests/tiny_vlm`` runs on, at the same pinned revisions, so they need
neither weights, transformers, torch nor OpenVINO. They skip when the Hub cannot be reached and nothing is cached.

The model list and the request media are shared with ``tests/tiny_vlm``: the golden snapshot here records the
preprocessing those HF parity tests validated (same files, same media).
"""

from __future__ import annotations

import importlib.util
import os
import shutil
import sys
import tempfile
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any, Dict, List, Tuple

import pytest

TESTS = Path(__file__).resolve().parents[1]
HUB_FILES = ["*.json", "*.jinja"]


def _load(name: str) -> ModuleType:
    """A module of ``tests/tiny_vlm`` under a private name (that directory is not a package)."""
    key = f"_openarc_tiny_vlm_{name}"
    if key not in sys.modules:
        spec = importlib.util.spec_from_file_location(key, TESTS / "tiny_vlm" / f"{name}.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[key] = module
        spec.loader.exec_module(module)
    return sys.modules[key]


TINY_MODELS = _load("build_fixtures").TINY_MODELS
media = _load("media")

ALL_MODES = ("text", "image", "video", "both")
# 2.6 checkpoints take no video; the tiny MiniCPM-V 4.6 config has no video token.
NO_VIDEO = {"minicpmv", "minicpmo", "minicpmv4_6"}
MODES = {m: tuple(mode for mode in ALL_MODES if m not in NO_VIDEO or mode in ("text", "image")) for m in TINY_MODELS}
SLICED = ("minicpmv", "minicpmo", "minicpmv4_5", "minicpmv4_6", "minicpm_ocr", "minicpmv4_7")
SLICED_SIZE = (600, 900)

#: (model, mode, image_size, frames) of every preprocessing case: the tiny_vlm parity cases.
CASES: List[Tuple[str, str, Tuple[int, int], int]] = (
    [(m, mode, (96, 128), 4) for m in TINY_MODELS for mode in MODES[m]]
    + [(m, "image", SLICED_SIZE, 4) for m in SLICED]
    + [("minicpmv4_5", "both", (96, 128), 8)]
)


def case_id(model: str, mode: str, image_size: Tuple[int, int], frames: int) -> str:
    out = f"{model}-{mode}"
    if tuple(image_size) != (96, 128):
        out += f"-{image_size[0]}x{image_size[1]}"
    if frames != 4:
        out += f"-{frames}f"
    return out


@lru_cache(maxsize=None)
def hub_dir(model_type: str) -> Path:
    """A directory holding only the JSON / template files of a tiny checkpoint (from the Hub cache or downloaded).

    The files are copied out of the Hub snapshot, which other tests may fill with the checkpoint's remote code."""
    from huggingface_hub import snapshot_download

    model = TINY_MODELS[model_type]
    try:
        snapshot = Path(snapshot_download(model.repo_id, revision=model.revision, allow_patterns=HUB_FILES, local_files_only=True))
    except Exception:
        try:
            snapshot = Path(snapshot_download(model.repo_id, revision=model.revision, allow_patterns=HUB_FILES))
        except Exception as exc:  # offline, rate limited, ...
            pytest.skip(f"cannot fetch {model.repo_id}@{model.revision[:8]} from the Hub: {type(exc).__name__}")
    out = Path(tempfile.gettempdir()) / "openarc_vlm_hub" / f"{model_type}-{model.revision[:12]}"
    for pattern in HUB_FILES:
        for source in snapshot.rglob(pattern):
            target = out / source.relative_to(snapshot)
            if not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                tmp = target.with_suffix(target.suffix + f".{os.getpid()}")
                shutil.copyfile(source, tmp)
                os.replace(tmp, target)
    return out


@lru_cache(maxsize=None)
def preprocessor(model_type: str):
    from src.engine.openvino.vlm.preprocess.registry import load_preprocessor

    return load_preprocessor(hub_dir(model_type))


def request(model_type: str, mode: str, image_size=(96, 128), frames: int = 4) -> Tuple[List[Dict[str, Any]], list, list]:
    """(messages, images, videos) of a ``text|image|video|both`` request, as the tiny_vlm parity tests send it."""
    from src.engine.openvino.vlm.preprocess.media import Video

    messages, images, videos, metadata, _ = media.request(mode, image_size, frames)
    return messages, images, [Video.of(v, m) for v, m in zip(videos, metadata or [])]


def prepare(model_type: str, mode: str, image_size=(96, 128), frames: int = 4):
    messages, images, videos = request(model_type, mode, image_size, frames)
    return preprocessor(model_type)(messages, images=images, videos=videos)
