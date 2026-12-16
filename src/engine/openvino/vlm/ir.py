"""One compiled IR of an optimum-intel export."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Mapping, Optional

import numpy as np
import openvino as ov


def ir_path(model_dir: str | Path, name: str) -> Path:
    """optimum-intel names every sub-model ``openvino_<name>_model.xml``."""
    return Path(model_dir) / f"openvino_{name}_model.xml"


class IRModel:
    """A compiled IR with one reusable infer request; outputs are copied out.

    Inputs are cast to the port's element type and fitted to its rank by adding or dropping leading unit axes, so
    callers pass the tensors' meaningful axes only (a ``[L]`` index for a ``[1, L]`` port, for example).
    """

    def __init__(self, core: ov.Core, path: Path, device: str, properties: Mapping, model: Optional[ov.Model] = None):
        self.path = Path(path)
        self.model = model if model is not None else core.read_model(self.path)
        self.compiled = core.compile_model(self.model, device, dict(properties))
        self.request = self.compiled.create_infer_request()
        self.inputs: Dict[str, ov.Output] = {}
        for port in self.compiled.inputs:
            for name in port.get_names():
                self.inputs[name] = port
        self.input_names = set(self.inputs)
        self.output_names = [port.get_any_name() for port in self.compiled.outputs]

    @property
    def name(self) -> str:
        return self.path.name

    def input_shape(self, name: str) -> ov.PartialShape:
        return self.inputs[name].get_partial_shape()

    def output_shape(self, name: str) -> ov.PartialShape:
        return self.compiled.output(name).get_partial_shape()

    def input_dtype(self, name: str) -> np.dtype:
        return self.inputs[name].get_element_type().to_dtype()

    def fit(self, name: str, value: np.ndarray) -> np.ndarray:
        """``value`` cast to the port's type, its rank fitted with leading unit axes."""
        port = self.inputs[name]
        value = np.asarray(value)
        rank = port.get_partial_shape().rank
        if rank.is_static:
            rank = rank.get_length()
            while value.ndim < rank:
                value = value[None]
            while value.ndim > rank and value.shape[0] == 1:
                value = value[0]
            if value.ndim != rank:
                raise ValueError(f"{self.name}: input {name} takes rank {rank}, got shape {value.shape}")
        return np.ascontiguousarray(value, dtype=port.get_element_type().to_dtype())

    def __call__(self, **inputs: np.ndarray) -> Dict[str, np.ndarray]:
        missing = {port.get_any_name() for port in self.compiled.inputs if not (port.get_names() & set(inputs))}
        if missing:
            raise ValueError(f"{self.name} needs inputs {sorted(missing)}, got {sorted(inputs)}")
        for name, value in inputs.items():
            self.request.set_tensor(self.inputs[name], ov.Tensor(self.fit(name, value)))
        self.request.infer()
        return {name: np.array(self.request.get_tensor(name).data, copy=True) for name in self.output_names}

    def first_output(self, **inputs: np.ndarray) -> np.ndarray:
        return self(**inputs)[self.output_names[0]]

    def release(self) -> None:
        self.request = None
        self.compiled = None
