"""Vision encoders: run a ``VisionJob``'s tensors through the export's vision IRs.

An encoder knows a dataflow between IRs (``architecture.Vision``), never a model: every shape, index, mask and
position it consumes was computed by the preprocessor. It returns the job's feature rows (those ``job.rows`` picks),
one per target, plus deepstack rows when the IRs produce them.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Callable, ClassVar, Dict, Mapping, Optional, Tuple

import numpy as np
import openvino as ov

from src.engine.openvino.vlm.architecture import Vision
from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.ir import IRModel, ir_path
from src.engine.openvino.vlm.preprocess.prepared import VisionJob

Compile = Callable[[str], IRModel]


@dataclass
class EncoderOutput:
    features: np.ndarray  # [rows, hidden]
    deepstack: Optional[np.ndarray] = None  # [layers, rows, hidden]


class Encoder:
    irs: ClassVar[Tuple[str, ...]] = ()
    #: Deepstack layers the encoder emits (0: none).
    deepstack_layers: int = 0

    def __init__(self, compile_ir: Compile, hidden_size: int):
        self.hidden_size = hidden_size
        self.models: Dict[str, IRModel] = {name: compile_ir(name) for name in self.irs}
        self.setup()

    def setup(self) -> None:
        pass

    def __call__(self, job: VisionJob) -> EncoderOutput:
        out = self.run(job)
        if job.rows is not None:
            if job.rows.size and job.rows.max() >= out.features.shape[0]:
                raise VisionInputError(f"The {job.modality} job keeps row {int(job.rows.max())} of {out.features.shape[0]}")
            deepstack = None if out.deepstack is None else out.deepstack[:, job.rows]
            out = EncoderOutput(out.features[job.rows], deepstack)
        return out

    def run(self, job: VisionJob) -> EncoderOutput:
        raise NotImplementedError

    def rows(self, value: np.ndarray) -> np.ndarray:
        return np.asarray(value, dtype=np.float32).reshape(-1, self.hidden_size)

    def release(self) -> None:
        for model in self.models.values():
            model.release()


class VisionEncoder(Encoder):
    """``vision_embeddings`` once, with the job's tensors as its inputs (those the IR takes)."""

    irs = ("vision_embeddings",)

    def run(self, job: VisionJob) -> EncoderOutput:
        model = self.models["vision_embeddings"]
        inputs = {name: value for name, value in job.inputs.items() if name in model.input_names}
        return EncoderOutput(self.rows(model.first_output(**inputs)))


class VisionPosMergerEncoder(Encoder):
    """Qwen: ``vision_embeddings`` on ``pixel_values``, plus the position embedding interpolated from the
    ``vision_embeddings_pos`` rows at ``pos_indices`` with ``pos_weights`` and put in ``pos_order``, then
    ``vision_embeddings_merger`` with ``attention_mask`` and ``rotary_pos_emb``; may emit deepstack features."""

    irs = ("vision_embeddings", "vision_embeddings_pos", "vision_embeddings_merger")

    def setup(self) -> None:
        merger = self.models["vision_embeddings_merger"]
        if "deepstack_feature_lists" in merger.output_names:
            layers = merger.output_shape("deepstack_feature_lists")[0]
            if layers.is_dynamic:
                raise ValueError("The vision merger's deepstack output must have a static layer count")
            self.deepstack_layers = layers.get_length()

    def run(self, job: VisionJob) -> EncoderOutput:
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
        if self.deepstack_layers:
            stack = np.asarray(out["deepstack_feature_lists"], dtype=np.float32)
            deepstack = stack.reshape(stack.shape[0], -1, self.hidden_size)
        return EncoderOutput(features, deepstack)


ENCODERS: Dict[Vision, type] = {Vision.SINGLE: VisionEncoder, Vision.POS_MERGER: VisionPosMergerEncoder}


def load_encoder(vision: Vision, model_dir: str | Path, core: ov.Core, device: str, properties: Mapping, hidden_size: int) -> Encoder:
    """Compile the IRs of the ``vision`` dataflow."""

    def compile_ir(name: str) -> IRModel:
        path = ir_path(model_dir, name)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; export the model with optimum-cli")
        return IRModel(core, path, device, properties)

    return ENCODERS[vision](compile_ir, hidden_size)
