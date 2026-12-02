"""NNCF patch + weight compression that keeps the released NVFP4 / MXFP8 experts of Inkling 2 in their own formats.

The released checkpoint (thinkingmachines/Inkling-2-Mini) stores the MoE experts of layers 0-19 in NVFP4 and of layers
20-23 in MXFP8. transformers dequantizes them on load, so the exported IR has float experts. Re-compressing them to
int4 costs ~10% weight error (see `measure_int4_error.py`); re-encoding them in their source formats can reproduce the
checkpoint values, if the encoder makes the same choices as the one that produced the checkpoint:

* NVFP4 (`patch_nncf_nvfp4`). NNCF's `CompressWeightsMode.NVFP4` differs from the release in two ways, both patched:
  - NNCF computes one FP32 second-level ("global") scale for the whole weight. The release has one per expert
    (`amax / 2688`), and a 3D expert weight holds all the experts of a layer. With a shared global scale, most
    experts' E4M3 block scales would be re-rounded. The patch uses one global scale per leading index of 3D weights.
  - NNCF always maps the maximum of a 16-value block to 6. The release uses "four over six": each block's maximum
    maps to 6 or to 4, whichever gives the lower mean absolute error. The patch does the same. On weights
    dequantized from such a checkpoint this recovers the original E2M1 codes and E4M3 block scales.
* MXFP8: NNCF's `MXFP8_E4M3` (E4M3 values, power-of-two UE8M0 scale per 32 values) is used as is.

`compress_like_checkpoint` runs on the exported IRs:
  language model: NVFP4 / MXFP8 for the expert weights, per layer as in the checkpoint's hf_quant_config.json; int8
  (asymmetric, per channel) for the other weights, except the MoE router and the loop message gates (fp32 in
  transformers), which stay as they are
  text embeddings, vision embeddings: int8
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

_PATCHED = {}

E2M1_VALUES = np.array([0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0], dtype=np.float32)
E4M3_MAX = 448.0
_EXPERTS_PER_CHUNK = 4


_E2M1_MIDPOINTS = (E2M1_VALUES[:-1] + E2M1_VALUES[1:]) / 2


def _round_e4m3(x: np.ndarray) -> np.ndarray:
    """Round nonnegative float32 values to the nearest float8_e4m3fn value (saturating at 448)."""
    import torch

    return torch.from_numpy(np.minimum(x, E4M3_MAX)).to(torch.float8_e4m3fn).float().numpy()


def _round_e2m1(x: np.ndarray) -> np.ndarray:
    """Round to the nearest E2M1 value (saturating at 6), ties to the even code as NNCF does."""
    magnitude = np.abs(x)
    index = np.searchsorted(_E2M1_MIDPOINTS, magnitude, side="left")  # a tie lands on the lower code
    tie = (magnitude == _E2M1_MIDPOINTS[np.minimum(index, len(_E2M1_MIDPOINTS) - 1)]) & (index % 2 == 1)
    return np.copysign(E2M1_VALUES[index + tie], x)


def _nvfp4_encode_blocks(blocks: np.ndarray, global_scale: np.ndarray):
    """
    blocks: (..., 16) float32, global_scale broadcastable to blocks[..., :1].
    Returns E2M1 values (float32, on the grid), E4M3 block scales (float32, on the grid; shape (..., 1)).
    """
    block_max = np.abs(blocks).max(-1, keepdims=True)
    best = None
    for target in (6.0, 4.0):
        scale = _round_e4m3(block_max / (target * global_scale))
        real_scale = np.where(scale > 0, scale * global_scale, 1.0)
        codes = _round_e2m1(blocks / real_scale)
        error = np.abs(codes * real_scale - blocks).mean(-1, keepdims=True)
        if best is None:
            best = [codes, scale, error]
        else:
            better = error < best[2]
            best = [np.where(better, codes, best[0]), np.where(better, scale, best[1]), np.minimum(error, best[2])]
    return best[0], best[1]


def nvfp4_quantize(weight: np.ndarray, reduction_axis: int, group_size: int = 16):
    """
    NVFP4 with "four over six" block scales and one global scale per leading index of 3D weights (per expert).

    weight: float32 array, `reduction_axis` the input-channel axis.
    Returns (codes, block_scales, global_scale) in NNCF's grouped layout: the reduction axis is split into
    (num_groups, group_size); block scales keep a size-1 group axis; global_scale broadcasts against them.
    """
    shape = list(weight.shape)
    shape[reduction_axis : reduction_axis + 1] = [shape[reduction_axis] // group_size, group_size]
    grouped = weight.reshape(shape)
    group_axis = reduction_axis + 1
    # (..., 16) layout for the computation
    moved = np.moveaxis(grouped, group_axis, -1)
    global_axes = tuple(range(1, moved.ndim)) if weight.ndim >= 3 else tuple(range(moved.ndim))
    amax = np.abs(moved).max(axis=global_axes, keepdims=True)
    global_scale = np.maximum(amax / (6.0 * E4M3_MAX), np.finfo(np.float32).tiny).astype(np.float32)

    codes = np.empty_like(moved)
    scales = np.empty(moved.shape[:-1] + (1,), dtype=np.float32)
    chunk = _EXPERTS_PER_CHUNK if weight.ndim >= 3 else moved.shape[0]
    for start in range(0, moved.shape[0], chunk):
        sl = slice(start, start + chunk)
        g = global_scale[sl] if weight.ndim >= 3 else global_scale
        codes[sl], scales[sl] = _nvfp4_encode_blocks(moved[sl], g)
    codes = np.moveaxis(codes, -1, group_axis)
    scales = np.moveaxis(scales, -1, group_axis)
    global_scale = np.moveaxis(global_scale, -1, group_axis)
    return codes, scales, global_scale


def patch_nncf_nvfp4():
    """Replace NNCF's NVFP4 quantization with `nvfp4_quantize` (other modes are untouched)."""
    if _PATCHED:
        return
    from nncf.parameters import CompressWeightsMode
    from nncf.quantization.algorithms.weight_compression import weight_lowering as wl
    from nncf.quantization.algorithms.weight_compression.parameters import CompressedWeight
    from nncf.tensor import Tensor, TensorBackend, TensorDataType

    original = wl.do_float_quantization

    def do_float_quantization(weight, config, reduction_axes=None, precomputed_scale=None):
        if config.mode != CompressWeightsMode.NVFP4:
            return original(weight, config, reduction_axes, precomputed_scale)
        if precomputed_scale is not None or reduction_axes is None or config.group_size == -1:
            return original(weight, config, reduction_axes, precomputed_scale)
        axes = reduction_axes if isinstance(reduction_axes, (tuple, list)) else (reduction_axes,)
        if len(axes) != 1:
            return original(weight, config, reduction_axes, precomputed_scale)
        if weight.backend == TensorBackend.ov:
            weight = weight.astype(TensorDataType.float32).as_numpy_tensor()
        data = np.asarray(weight.data, dtype=np.float32)
        axis = axes[0] % data.ndim
        codes, scales, global_scale = nvfp4_quantize(data, axis, config.group_size)
        return CompressedWeight(tensor=Tensor(codes), scale=Tensor(scales), global_scale=Tensor(global_scale))

    wl.do_float_quantization = do_float_quantization
    _PATCHED["do_float_quantization"] = original


# --------------------------------------------------------------------------------------------------------------------
# Compression of the exported IRs
# --------------------------------------------------------------------------------------------------------------------


def expert_formats(model_name_or_path: str) -> dict[int, str]:
    """{layer index: "nvfp4" | "mxfp8"} of the expert weights, from the checkpoint's hf_quant_config.json."""
    path = Path(model_name_or_path) / "hf_quant_config.json"
    if not path.is_file():
        if Path(model_name_or_path).is_dir():
            raise ValueError(f"{model_name_or_path} has no hf_quant_config.json: not an NVFP4 / MXFP8 checkpoint")
        from huggingface_hub import hf_hub_download

        path = Path(hf_hub_download(model_name_or_path, "hf_quant_config.json"))
    groups = json.loads(path.read_text())["model"]["parameter_groups"]
    formats = {}
    for group in groups:
        fmt = {"nvfp4_nearest": "nvfp4", "mxfp8_nearest": "mxfp8"}.get(group.get("weight_transform"))
        if fmt is None:
            continue
        for name in group["tensors"]:
            m = re.match(r"model\.llm\.layers\.(\d+)\.mlp\.experts\.w(13|2)_weight$", name)
            if m:
                formats[int(m.group(1))] = fmt
    return formats


# MatMuls whose weights stay uncompressed: router, loop message gates (fp32 modules in transformers)
_KEEP_FLOAT = re.compile(r"\.mlp\.gate/|message_gate\.(forget|message)_gate_proj/")
_EXPERT = re.compile(r"\.layers\.(\d+)\.mlp\.experts/")


_WEIGHTED_TYPES = {
    "MatMul",
    "Gather",
    "Convolution",
    "GroupConvolution",
    "ConvolutionBackpropData",
    "GroupConvolutionBackpropData",
}


def _matmuls(model) -> list[str]:
    return [op.get_friendly_name() for op in model.get_ops() if op.get_type_name() == "MatMul"]


def _compress(model, mode, names: set[str], **kwargs):
    """compress_weights restricted to the nodes in `names`: every other node is ignored. Notably the short
    convolutions (GroupConvolution, fp32 in transformers) and the NNCF backup precision never touch other weights."""
    import nncf

    if not names:
        return model
    # only the node types NNCF compresses: ignoring the weight Constant / Convert of a target would skip it too
    ignored = [
        op.get_friendly_name()
        for op in model.get_ops()
        if op.get_type_name() in _WEIGHTED_TYPES and op.get_friendly_name() not in names
    ]
    if mode not in (nncf.CompressWeightsMode.INT8_ASYM, nncf.CompressWeightsMode.INT8_SYM):
        kwargs.update(ratio=1.0, all_layers=True)
    return nncf.compress_weights(
        model, mode=mode, ignored_scope=nncf.IgnoredScope(names=ignored, validate=False), **kwargs
    )


def compress_like_checkpoint(output: Path, model_name_or_path: str, other: str = "int8"):
    """
    Compresses the exported IRs in `output` in place: experts as in the checkpoint, other weights `other`
    ("int8" or "none").
    """
    import nncf
    import openvino as ov

    patch_nncf_nvfp4()
    formats = expert_formats(model_name_or_path)
    if not formats:
        raise ValueError(f"{model_name_or_path}: no NVFP4 / MXFP8 experts in hf_quant_config.json")
    core = ov.Core()
    output = Path(output)

    path = output / "openvino_language_model.xml"
    model = core.read_model(path)
    nodes = _matmuls(model)
    experts = {n: int(_EXPERT.search(n).group(1)) for n in nodes if _EXPERT.search(n)}
    nvfp4 = {n for n, layer in experts.items() if formats.get(layer) == "nvfp4"}
    mxfp8 = {n for n, layer in experts.items() if formats.get(layer) == "mxfp8"}
    missing = sorted({layer for layer in experts.values() if layer not in formats})
    if missing:
        raise ValueError(f"no checkpoint format for the experts of layers {missing}")
    print(f"language model: {len(nvfp4)} NVFP4 and {len(mxfp8)} MXFP8 expert matmuls")
    model = _compress(model, nncf.CompressWeightsMode.NVFP4, nvfp4, group_size=16)
    model = _compress(model, nncf.CompressWeightsMode.MXFP8_E4M3, mxfp8, group_size=32)
    if other == "int8":
        rest = {n for n in nodes if n not in experts and not _KEEP_FLOAT.search(n)}
        model = _compress(model, nncf.CompressWeightsMode.INT8_ASYM, rest)
    _save(model, path)

    if other == "int8":
        for name in ("openvino_text_embeddings_model.xml", "openvino_vision_embeddings_model.xml"):
            path = output / name
            model = core.read_model(path)
            weighted = {op.get_friendly_name() for op in model.get_ops() if op.get_type_name() in ("MatMul", "Gather")}
            model = _compress(model, nncf.CompressWeightsMode.INT8_ASYM, weighted)
            _save(model, path)


def _save(model, path: Path):
    import openvino as ov

    tmp = path.with_name(path.stem + ".tmp.xml")
    ov.save_model(model, tmp, compress_to_fp16=False)
    del model
    tmp.replace(path)
    tmp.with_suffix(".bin").replace(path.with_suffix(".bin"))
