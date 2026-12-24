"""The ``model_type`` of each model the openvino engine defines (``model_desc.ArcModelDesc``).

A model is registered with the ``model_type`` its export's ``config.json`` carries; that value selects its
``ArcModelDesc`` definition, and the load checks the export's ``config.json`` and graphs against it. The server's
``ModelType`` takes these values from here, so adding a model only touches the engine's definitions.

This module imports nothing heavy: the CLI and the server schemas read it at startup.
"""

from __future__ import annotations

from enum import Enum
from typing import FrozenSet


class ArcModelType(str, Enum):
    """``config.json`` ``model_type`` of every ``ArcModelDesc`` member, one each."""

    QWEN3_VL = "qwen3_vl"
    QWEN3_5 = "qwen3_5"
    QWEN3_5_MOE = "qwen3_5_moe"
    QWEN4 = "qwen4"
    QWEN4_EXP = "qwen4_exp"
    QWEN4_MOE = "qwen4_moe"
    GEMMA4 = "gemma4"
    GEMMA4_UNIFIED = "gemma4_unified"
    MUSE_GLIMMER = "muse_glimmer"
    MINICPMV4_7 = "minicpmv4_7"
    LFM3_VL = "lfm3_vl"
    LFM3_OMNI = "lfm3_omni"


#: Model types that take images and videos besides text: the server routes them to its vision-language workers.
#: (Every model the engine defines so far is one.)
VISION_LANGUAGE: FrozenSet[str] = frozenset(t.value for t in ArcModelType)


def is_arc_model_type(value: object) -> bool:
    """Whether ``value`` (a ``ModelType``, an ``ArcModelType`` or a string) is a model type this engine defines."""
    return str(getattr(value, "value", value)) in {t.value for t in ArcModelType}


__all__ = ["VISION_LANGUAGE", "ArcModelType", "is_arc_model_type"]
