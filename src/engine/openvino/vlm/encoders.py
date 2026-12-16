"""Vision encoders: run a ``VisionJob``'s tensors through the export's vision IRs.

An encoder knows a dataflow between IRs, never a model: every shape, index, mask and position it consumes was
computed by the preprocessor (``preprocess.prepared`` documents each kind's inputs). It returns one feature row per
job target, plus deepstack rows when the IRs produce them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, ClassVar, Dict, Mapping, Optional, Tuple, Type

import numpy as np
import openvino as ov

from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.ir import IRModel, ir_path
from src.engine.openvino.vlm.preprocess.prepared import (
    ENCODER_VISION,
    ENCODER_VISION_POS_MERGER,
    ENCODER_VISION_RESAMPLER,
    VisionJob,
)

Compile = Callable[[str], IRModel]


@dataclass
class EncoderOutput:
    features: np.ndarray  # [rows, hidden]
    deepstack: Optional[np.ndarray] = None  # [layers, rows, hidden]


class Encoder:
    kind: ClassVar[str] = ""
    irs: ClassVar[Tuple[str, ...]] = ()

    def __init__(self, compile_ir: Compile, hidden_size: int):
        self.hidden_size = hidden_size
        self.models: Dict[str, IRModel] = {name: compile_ir(name) for name in self.irs}
        self.setup()

    def setup(self) -> None:
        pass

    def __call__(self, job: VisionJob) -> EncoderOutput:
        raise NotImplementedError

    def rows(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(value, dtype=np.float32).reshape(-1, self.hidden_size)

    def release(self) -> None:
        for model in self.models.values():
            model.release()


class VisionEncoder(Encoder):
    """``vision_embeddings`` once, with the job's tensors as its inputs."""

    kind = ENCODER_VISION
    irs = ("vision_embeddings",)

    def __call__(self, job: VisionJob) -> EncoderOutput:
        model = self.models["vision_embeddings"]
        inputs = {name: value for name, value in job.inputs.items() if name in model.input_names}
        return EncoderOutput(self.rows(model.first_output(**inputs)))


class VisionPosMergerEncoder(Encoder):
    """Patch embedding, interpolated position embedding, then the merger (block attention + rotary)."""

    kind = ENCODER_VISION_POS_MERGER
    irs = ("vision_embeddings", "vision_embeddings_pos", "vision_embeddings_merger")

    def setup(self) -> None:
        self.has_deepstack = "deepstack_feature_lists" in self.models["vision_embeddings_merger"].output_names

    def __call__(self, job: VisionJob) -> EncoderOutput:
        x = job.inputs
        pixels = np.asarray(x["pixel_values"], dtype=np.float32)
        hidden = self.models["vision_embeddings"].first_output(hidden_states=pixels.reshape(pixels.shape[0], -1))
        corners = self.models["vision_embeddings_pos"].first_output(input=x["pos_indices"])  # [corners, patches, D]
        pos = np.einsum("cn,cnd->nd", np.asarray(x["pos_weights"], dtype=np.float32), corners.astype(np.float32))
        hidden = hidden + pos[np.asarray(x["pos_order"], dtype=np.int64)]
        out = self.models["vision_embeddings_merger"](
            hidden_states=hidden, attention_mask=x["attention_mask"], rotary_pos_emb=x["rotary_pos_emb"]
        )
        features = self.rows(out["last_hidden_state"])
        deepstack = None
        if self.has_deepstack:
            stack = np.asarray(out["deepstack_feature_lists"], dtype=np.float32)
            deepstack = stack.reshape(stack.shape[0], -1, self.hidden_size)
        return EncoderOutput(features, deepstack)


class VisionResamplerEncoder(Encoder):
    """A padded crop batch through ``vision_embeddings``, its rows regrouped into ``resampler`` batches."""

    kind = ENCODER_VISION_RESAMPLER
    irs = ("vision_embeddings", "resampler")

    def setup(self) -> None:
        self.mask_is_bool = self.models["resampler"].input_dtype("key_padding_mask") == np.bool_

    def __call__(self, job: VisionJob) -> EncoderOutput:
        x = job.inputs
        vision = self.models["vision_embeddings"].first_output(
            pixel_values=x["pixel_values"], patch_attention_mask=x["patch_attention_mask"], position_ids=x["position_ids"]
        )
        flat = vision.reshape(-1, vision.shape[-1]).astype(np.float32, copy=False)
        index = np.asarray(x["feature_index"], dtype=np.int64)
        if index.size and index.max() >= flat.shape[0]:
            raise VisionInputError(f"feature_index reaches row {int(index.max())}; the vision encoder produced {flat.shape[0]}")
        gathered = np.concatenate([flat, np.zeros((1, flat.shape[1]), dtype=np.float32)])[np.where(index < 0, flat.shape[0], index)]
        padding = np.asarray(x["key_padding_mask"], dtype=bool)
        mask = padding if self.mask_is_bool else np.where(padding, -np.inf, 0.0).astype(np.float32)
        out = self.models["resampler"].first_output(image_feature=gathered, pos_embed=x["pos_embed"], key_padding_mask=mask)
        return EncoderOutput(self.rows(out))


ENCODERS: Dict[str, Type[Encoder]] = {cls.kind: cls for cls in (VisionEncoder, VisionPosMergerEncoder, VisionResamplerEncoder)}


def load_encoders(
    kinds, model_dir: str | Path, core: ov.Core, device: str, properties: Mapping, hidden_size: int
) -> Dict[str, Encoder]:
    """Compile the IRs of every encoder kind in ``kinds`` (shared IRs are compiled once)."""
    cache: Dict[str, IRModel] = {}

    def compile_ir(name: str) -> IRModel:
        if name not in cache:
            path = ir_path(model_dir, name)
            if not path.exists():
                raise FileNotFoundError(f"{path} is missing; export the model with optimum-cli")
            cache[name] = IRModel(core, path, device, properties)
        return cache[name]

    out: Dict[str, Encoder] = {}
    for kind in kinds:
        if kind not in ENCODERS:
            raise ValueError(f"Unknown vision encoder kind {kind!r}; known: {', '.join(sorted(ENCODERS))}")
        out[kind] = ENCODERS[kind](compile_ir, hidden_size)
    return out
