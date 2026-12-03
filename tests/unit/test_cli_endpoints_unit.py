"""Server endpoints the Go CLI relies on for work that needs Python libraries:
synthetic bench inputs, OpenVINO device queries and IR inspection."""

import asyncio
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict, List

import pytest  # type: ignore[import]
from fastapi import HTTPException
from pydantic import ValidationError

import src.server.routes.openarc as openarc_module
from src.server.schemas.registration import ModelType
from src.server.schemas.requests_internal import InspectIRRequest, OpenArcBenchRequest
from src.server.utils import bench_inputs, devices, inspect_ir


# ---- OpenArcBenchRequest ----


def test_bench_request_accepts_exactly_one_input() -> None:
    OpenArcBenchRequest(model="m", input_ids=[1, 2])
    OpenArcBenchRequest(model="m", prompt="hi")
    OpenArcBenchRequest(model="m", input_tokens=16, depth=32)


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        {"input_ids": [1], "prompt": "hi"},
        {"input_ids": [1], "input_tokens": 4},
        {"prompt": "hi", "input_tokens": 4},
        {"prompt": "hi", "depth": 8},
        {"input_tokens": 0},
        {"input_tokens": 4, "depth": -1},
    ],
)
def test_bench_request_rejects_bad_inputs(kwargs: Dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        OpenArcBenchRequest(model="m", **kwargs)


# ---- /openarc/bench input synthesis ----


class _BenchRegistry:
    def __init__(self, record: Any) -> None:
        self._record = record

    def get_record(self, model_name: str) -> Any:
        return self._record if self._record and self._record.model_name == model_name else None


class _BenchWorkers:
    def __init__(self) -> None:
        self.configs: List[Any] = []

    async def generate(self, model_name: str, config: Any) -> Dict[str, Any]:
        self.configs.append(config)
        return {"metrics": {"ttft (s)": 0.1}}


def _record(model_type: ModelType) -> SimpleNamespace:
    return SimpleNamespace(model_name="m", model_path="/models/m", model_type=model_type)


@pytest.fixture
def workers(monkeypatch: pytest.MonkeyPatch) -> _BenchWorkers:
    w = _BenchWorkers()
    monkeypatch.setattr(openarc_module, "_workers", w)
    monkeypatch.setattr(
        bench_inputs,
        "random_input_ids",
        lambda path, n, depth=0: list(range(depth + n)),
    )
    monkeypatch.setattr(
        bench_inputs,
        "calibrated_prompt",
        lambda path, n, depth=0: f"{path}:{depth + n}",
    )
    return w


def test_bench_synthesizes_input_ids_for_llm(monkeypatch, workers) -> None:
    monkeypatch.setattr(openarc_module, "_registry", _BenchRegistry(_record(ModelType.LLM)))
    req = OpenArcBenchRequest(model="m", input_tokens=4, depth=2, max_tokens=8)

    result = asyncio.run(openarc_module.benchmark(req))

    assert result == {"metrics": {"ttft (s)": 0.1}}
    assert workers.configs[0].input_ids == [0, 1, 2, 3, 4, 5]
    assert workers.configs[0].max_tokens == 8


def test_bench_synthesizes_calibrated_prompt_for_vlm(monkeypatch, workers) -> None:
    monkeypatch.setattr(openarc_module, "_registry", _BenchRegistry(_record(ModelType.VLM)))
    req = OpenArcBenchRequest(model="m", input_tokens=4, depth=2)

    asyncio.run(openarc_module.benchmark(req))

    assert workers.configs[0].prompt == "/models/m:6"


def test_bench_synthesis_rejects_unloaded_model(monkeypatch, workers) -> None:
    monkeypatch.setattr(openarc_module, "_registry", _BenchRegistry(None))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(openarc_module.benchmark(OpenArcBenchRequest(model="m", input_tokens=4)))
    assert exc.value.status_code == 400
    assert "not loaded" in exc.value.detail


def test_bench_synthesis_rejects_non_text_model(monkeypatch, workers) -> None:
    monkeypatch.setattr(openarc_module, "_registry", _BenchRegistry(_record(ModelType.KOKORO)))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(openarc_module.benchmark(OpenArcBenchRequest(model="m", input_tokens=4)))
    assert exc.value.status_code == 400


# ---- /openarc/devices ----


class _FakeCore:
    available_devices = ["CPU", "GPU.0"]

    def get_property(self, device: str, key: str) -> Any:
        if key == "SUPPORTED_PROPERTIES":
            return ["SUPPORTED_PROPERTIES", "FULL_DEVICE_NAME", "OPTIMIZATION_CAPABILITIES", "BAD"]
        if key == "FULL_DEVICE_NAME":
            return f"Fake {device}"
        if key == "OPTIMIZATION_CAPABILITIES":
            return ("FP32", "INT8")
        raise TypeError("unsupported")


@pytest.fixture
def fake_core(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(devices.ov, "Core", _FakeCore)


def test_devices_lists_ids_and_full_names(fake_core) -> None:
    result = asyncio.run(openarc_module.get_devices())
    assert result == {
        "devices": [
            {"id": "CPU", "full_name": "Fake CPU"},
            {"id": "GPU.0", "full_name": "Fake GPU.0"},
        ]
    }


def test_device_properties_stringifies_values(fake_core) -> None:
    result = asyncio.run(openarc_module.get_device_properties(device="CPU"))
    assert result == {
        "devices": {
            "CPU": {
                "FULL_DEVICE_NAME": "Fake CPU",
                "OPTIMIZATION_CAPABILITIES": "FP32, INT8",
                "BAD": "UNSUPPORTED TYPE",
            }
        }
    }


def test_device_properties_covers_every_device(fake_core) -> None:
    result = asyncio.run(openarc_module.get_device_properties(device=None))
    assert list(result["devices"]) == ["CPU", "GPU.0"]


# ---- /openarc/inspect-ir ----


def test_parse_search_targets_splits_commas() -> None:
    assert inspect_ir.parse_search_targets(["MatMul, Add", "Softmax"]) == ["MatMul", "Add", "Softmax"]
    assert inspect_ir.parse_search_targets([]) == []
    with pytest.raises(inspect_ir.InspectIRError):
        inspect_ir.parse_search_targets([" , "])


def test_inspect_ir_missing_path_is_400(tmp_path: Path) -> None:
    req = InspectIRRequest(path=str(tmp_path / "nope"))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(openarc_module.inspect_openvino_ir(req))
    assert exc.value.status_code == 400


def test_inspect_ir_dir_without_model_xml_is_400(tmp_path: Path) -> None:
    (tmp_path / "openvino_tokenizer.xml").write_text("<net/>", encoding="utf-8")
    req = InspectIRRequest(path=str(tmp_path))
    with pytest.raises(HTTPException) as exc:
        asyncio.run(openarc_module.inspect_openvino_ir(req))
    assert exc.value.status_code == 400
    assert "_model.xml" in exc.value.detail
