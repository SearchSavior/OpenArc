"""Hub-fetched model files for the VLM pre/post-processing unit tests.

The preprocessors and output parsers read only a checkpoint's JSON and template files (``config.json``,
``tokenizer.json``, ``tokenizer_config.json``, processor configs, ``chat_template.jinja``). These tests download
exactly those files, at pinned revisions, so they need neither weights, transformers, torch nor OpenVINO. They skip
when the Hub cannot be reached and nothing is cached.

Two sets of checkpoints:

* ``TINY_MODELS``: the tiny random checkpoints ``tests/tiny_vlm`` runs on. Their weights only make numeric parity
  checks meaningful; the preprocessing golden snapshot here records what those HF parity tests validated (same
  files, same media).
* ``RELEASED``: the vendors' released checkpoints. Their tokenizer, chat template, config and generation config are
  the design the output parsers and token-id enums follow, so those tests run on these files (tiny exports can
  carry stale or reduced copies, e.g. a ``generation_config.json`` missing a stop id).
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
from typing import Any, Dict, List, NamedTuple, Optional, Tuple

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
MODES = {m: ALL_MODES for m in TINY_MODELS}
MINICPMV4_7 = "MiniCPMV4_7ForConditionalGeneration"
SLICED = (MINICPMV4_7,)
SLICED_SIZE = (600, 900)

#: (model, mode, image_size, frames) of every preprocessing case: the tiny_vlm parity cases.
CASES: List[Tuple[str, str, Tuple[int, int], int]] = (
    [(m, mode, (96, 128), 4) for m in TINY_MODELS for mode in MODES[m]]
    + [(m, "image", SLICED_SIZE, 4) for m in SLICED]
)


def architecture_name(name: str) -> str:
    """The ``Architecture`` member a tiny export or released checkpoint is keyed by (``<class name>[-<tag>]``)."""
    return name.split("-")[0]


def case_id(model: str, mode: str, image_size: Tuple[int, int], frames: int) -> str:
    out = f"{model}-{mode}"
    if tuple(image_size) != (96, 128):
        out += f"-{image_size[0]}x{image_size[1]}"
    if frames != 4:
        out += f"-{frames}f"
    return out


class Released(NamedTuple):
    repo_id: str
    revision: str
    #: Subfolder whose files replace the root's (Qwen4 keeps its Hugging Face tokenizer and Jinja template in
    #: ``tokenizer-compat/``; the root holds its tiktoken tokenizer).
    tokenizer_subfolder: Optional[str] = None


#: One released checkpoint per supported architecture (and per size where the language model differs), keyed like
#: ``TINY_MODELS``. Dense Qwen4 has no first-party release: Qwen4 ships only as the MoE 35B-A3B.
RELEASED: Dict[str, Released] = {
    "Qwen3VLForConditionalGeneration": Released("Qwen/Qwen3-VL-2B-Instruct", "89644892e4d85e24eaac8bacfd4f463576704203"),
    "Qwen3_5ForConditionalGeneration": Released("Qwen/Qwen3.5-0.8B", "2fc06364715b967f1860aea9cf38778875588b17"),
    "Qwen3_5MoeForConditionalGeneration": Released("Qwen/Qwen3.5-35B-A3B", "2508b2437e382c605eb0fc52b83f5545960f6b4a"),
    "Qwen4ExpForConditionalGeneration": Released("Qwen/Qwen3.8-Flash-Next", "812d96e10a0dd82b69d749e68693698cf6c36daa"),
    "Qwen4MoeForConditionalGeneration": Released("Qwen/Qwen4-35B-A3B", "c93e56b88723044caa5fb44d752795e41f7a0cc8", "tokenizer-compat"),
    "Gemma4ForConditionalGeneration": Released("google/gemma-4-E2B-it", "4adf15748de9e1a0097b6274cee9c15836c41c37"),
    "Gemma4ForConditionalGeneration-31B": Released("google/gemma-4-31B-it", "842da3794eaa0b77d5f08bae87a17459d91ff475"),
    "Gemma4ForConditionalGeneration-MoE": Released("google/gemma-4-26B-A4B-it", "4d7ae4984b7db7de8f8457170b3f1a419ee76d52"),
    "Gemma4UnifiedForConditionalGeneration": Released("google/gemma-4-12B-it", "43c9d014b231474fa7212dbb48a762566c2b255d"),
    "MuseGlimmerForConditionalGeneration": Released("meta-models/Muse-Glimmer-30B", "1b461a261934254dc8f8a1cdce71687c72498b50"),
    "MiniCPMV4_7ForConditionalGeneration": Released("openbmb/MiniCPM-V-4.7-1B", "ad9bf379feb71204c888b22923d63322452407f9"),
    "Lfm3VlForConditionalGeneration": Released("LiquidAI/LFM3-VL-2B", "2c4698d322e04fd09df81e41d9a21dbe88b438ea"),
    "Lfm3OmniForConditionalGeneration": Released("LiquidAI/LFM3-Omni-2B", "8a1db8d1217a2d50931d2b2e65038c9b362e2a83"),
}


def snapshot(repo_id: str, revision: str, patterns=HUB_FILES) -> Path:
    """The Hub snapshot of ``patterns`` at ``revision`` (cache first); skips the test when it cannot be fetched."""
    from huggingface_hub import snapshot_download

    kwargs = dict(revision=revision, allow_patterns=patterns, ignore_patterns=["*.safetensors.index.json"])
    try:
        local = Path(snapshot_download(repo_id, local_files_only=True, **kwargs))
        if "*.json" in patterns and next(local.rglob("tokenizer.json"), None) is None:  # filled file by file: partial
            raise FileNotFoundError(local)
        return local
    except Exception:
        try:
            return Path(snapshot_download(repo_id, **kwargs))
        except Exception as exc:  # offline, rate limited, gated, ...
            pytest.skip(f"cannot fetch {repo_id}@{revision[:8]} from the Hub: {type(exc).__name__}")


def _copy(source: Path, target: Path) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + f".{os.getpid()}")
    shutil.copyfile(source, tmp)
    os.replace(tmp, target)


def _files_dir(name: str, repo_id: str, revision: str, subfolder: Optional[str] = None) -> Path:
    """A directory holding only the JSON / template files of a checkpoint (``subfolder``'s files over the root's).

    The files are copied out of the Hub snapshot, which other tests may fill with the checkpoint's remote code."""
    snap = snapshot(repo_id, revision)
    out = Path(tempfile.gettempdir()) / "openarc_vlm_hub" / f"{name}-{revision[:12]}"
    if not (out / "config.json").exists() or not (out / "tokenizer.json").exists():
        for pattern in HUB_FILES:
            for source in snap.glob(pattern):
                _copy(source, out / source.name)
        if subfolder is not None:
            for pattern in HUB_FILES:
                for source in (snap / subfolder).glob(pattern):
                    _copy(source, out / source.name)
    return out


@lru_cache(maxsize=None)
def hub_dir(name: str) -> Path:
    """The JSON / template files of a tiny checkpoint."""
    model = TINY_MODELS[name]
    return _files_dir(name, model.repo_id, model.revision)


@lru_cache(maxsize=None)
def released_dir(name: str) -> Path:
    """The JSON / template files of a released checkpoint."""
    model = RELEASED[name]
    return _files_dir(f"released-{name}", model.repo_id, model.revision, model.tokenizer_subfolder)


def architecture(name: str):
    from src.engine.openvino.vlm.architecture import Architecture

    return Architecture[architecture_name(name)]


@lru_cache(maxsize=None)
def preprocessor(name: str):
    return architecture(name).preprocessor(hub_dir(name))


@lru_cache(maxsize=None)
def released_preprocessor(name: str):
    return architecture(name).preprocessor(released_dir(name))


def output_format(pre):
    """The output format of a preprocessor's architecture, on its tokenizer."""
    from src.engine.openvino.vlm.postprocess.parser import OutputFormat

    description = pre.architecture.description
    return OutputFormat(pre.tokenizer, description.vocab, description.parser)


def request(name: str, mode: str, image_size=(96, 128), frames: int = 4) -> Tuple[List[Dict[str, Any]], list, list]:
    """(messages, images, videos) of a ``text|image|video|both`` request, as the tiny_vlm parity tests send it."""
    from src.engine.openvino.vlm.preprocess.media import Video

    messages, images, videos, metadata, _ = media.request(mode, image_size, frames)
    return messages, images, [Video.of(v, m) for v, m in zip(videos, metadata or [])]


def prepare(name: str, mode: str, image_size=(96, 128), frames: int = 4):
    messages, images, videos = request(name, mode, image_size, frames)
    return preprocessor(name)(messages, images=images, videos=videos)
