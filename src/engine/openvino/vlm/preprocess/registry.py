"""``config.json`` ``model_type`` -> ``Preprocessor`` subclass (imported on first use)."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Type

from src.engine.openvino.vlm.preprocess.base import Preprocessor, read_json

_PREPROCESSORS: Dict[str, str] = {
    "qwen3_vl": "qwen:QwenVLPreprocessor",
    "qwen3_5": "qwen:Qwen3_5Preprocessor",
    "qwen3_5_moe": "qwen:Qwen3_5Preprocessor",
    "qwen4": "qwen:Qwen3_5Preprocessor",
    "qwen4_exp": "qwen:Qwen3_5Preprocessor",
    "qwen4_moe": "qwen:Qwen3_5Preprocessor",
    "gemma4": "gemma4:Gemma4Preprocessor",
    "gemma4_unified": "gemma4:Gemma4Preprocessor",
    "muse_glimmer": "muse_glimmer:MuseGlimmerPreprocessor",
    "lfm3_vl": "lfm3:LFM3VLPreprocessor",
    "lfm3_omni": "lfm3:LFM3OmniPreprocessor",
    "minicpmv": "minicpm:ClassicMiniCPMPreprocessor",
    "minicpmo": "minicpm:ClassicMiniCPMPreprocessor",
    "minicpmv4_6": "minicpm:NativeMiniCPMPreprocessor",
    "minicpm_ocr": "minicpm:NativeMiniCPMPreprocessor",
    "minicpmv4_7": "minicpm:MiniCPMV4_7Preprocessor",
}


def supported_model_types() -> List[str]:
    return sorted(_PREPROCESSORS)


def is_supported(config: Dict[str, Any]) -> bool:
    return config.get("model_type") in _PREPROCESSORS


def preprocessor_class(model_type: Optional[str]) -> Type[Preprocessor]:
    target = _PREPROCESSORS.get(model_type or "")
    if target is None:
        raise ValueError(f"model_type {model_type!r} is not supported by the OpenVINO VLM engine; supported: {', '.join(supported_model_types())}")
    module_name, class_name = target.split(":")
    module = importlib.import_module(f"src.engine.openvino.vlm.preprocess.{module_name}")
    cls = getattr(module, class_name)
    if model_type not in cls.model_types:
        raise RuntimeError(f"{class_name} does not declare model_type {model_type!r}")
    return cls


def load_preprocessor(model_dir: str | Path, config: Optional[Dict[str, Any]] = None) -> Preprocessor:
    """The preprocessor of a checkpoint or export directory (``config.json``, ``tokenizer.json``, processor configs)."""
    config = config if config is not None else read_json(Path(model_dir) / "config.json")
    return preprocessor_class(config.get("model_type"))(model_dir, config)
