"""Optional NNCF weight compression of the built models, with the settings optimum-intel's exporter applies.

``optimum-cli export openvino --weight-format int8|int4`` compresses a VLM's language model with the requested
mode (int8: INT8_ASYM per channel; int4: INT4_SYM/ASYM with a group size and ratio, the rest INT8_ASYM) and every
other sub-model with INT8_SYM per channel, then drops the language model's f16 KV-cache flag so the plugin picks its
default (compressed) KV-cache precision. Doing the same here gives the plugins the same decompression patterns, so
they select the same compressed-weight kernels as for an exported IR. Needs the ``nncf`` package.
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import openvino as ov

logger = logging.getLogger(__name__)

WEIGHT_FORMATS = ("fp16", "int8", "int4")


def _drop_f16_kv_cache_flag(model: ov.Model) -> None:
    if model.has_rt_info(["runtime_options", "KV_CACHE_PRECISION"]):
        options = model.get_rt_info("runtime_options").value
        if str(options.get("KV_CACHE_PRECISION")) == "f16":
            options.pop("KV_CACHE_PRECISION")
            model.set_rt_info(options, "runtime_options")


def compress_models(
    models: Dict[str, ov.Model],
    weight_format: str,
    group_size: Optional[int] = None,
    ratio: Optional[float] = None,
    sym: bool = False,
) -> Dict[str, ov.Model]:
    """Compress the models of ``graph.build_models`` in place (and return them)."""
    if weight_format in (None, "", "fp16", "f16"):
        return models
    if weight_format not in WEIGHT_FORMATS:
        raise ValueError(f"weight_format must be one of {WEIGHT_FORMATS}, got {weight_format!r}")
    try:
        import nncf
    except ImportError as exc:
        raise ImportError(f"weight_format={weight_format} needs NNCF (pip install nncf)") from exc

    if weight_format == "int8":
        lm_kwargs = {"mode": nncf.CompressWeightsMode.INT8_ASYM}
    else:
        lm_kwargs = {
            "mode": nncf.CompressWeightsMode.INT4_SYM if sym else nncf.CompressWeightsMode.INT4_ASYM,
            "group_size": group_size or 128,
            "ratio": 1.0 if ratio is None else ratio,
        }
    for role, model in models.items():
        if role == "language":
            logger.info("Compressing the language model weights: %s", lm_kwargs)
            models[role] = nncf.compress_weights(model, **lm_kwargs)
            _drop_f16_kv_cache_flag(models[role])
        else:
            models[role] = nncf.compress_weights(model, mode=nncf.CompressWeightsMode.INT8_SYM)
    return models
