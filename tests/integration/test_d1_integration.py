"""d1 decision models on OpenVINO: OpenArc's System One answers against d1's own PyTorch answers and the model
cards' examples, at each exported weight format, and through the server.

Exports are found as TEST_MODEL_PATH/<name>-<format> (`src.engine.openvino.d1.export`), e.g. d1-2B-int8; a missing
one skips. They run on OPENARC_TEST_DEVICE (CPU by default). The reference answers
(tests/data/d1/reference_answers_*.json) are d1's fp32 PyTorch outputs.
"""

import base64
import gc
import json
import os
import sys
import time
from pathlib import Path

import pytest

from test_model_path import model_path

sys.path.insert(0, str(Path(__file__).parents[1] / "unit"))
from d1_support import DATA, materialize  # noqa: E402

from src.engine.openvino.d1.bench import decision, probabilities  # noqa: E402
from src.engine.openvino.d1.pipeline import D1Pipeline  # noqa: E402
from src.server.schemas.modeling.contract_d1 import SystemOneInput  # noqa: E402

NAMES = ("d1-2B", "d1-Omni-2B")
# how far a format's answers may move from fp32: decisions it must keep, probability and box-edge drift
TOLERANCE = {
    "fp16": {"decisions": 1.0, "probability": 0.01, "edge": 0.01},
    "int8": {"decisions": 1.0, "probability": 0.05, "edge": 0.02},
    "int4": {"decisions": 0.9, "probability": 0.25, "edge": 0.08},  # d1-Omni int4: a box edge moves 0.063
}
DEVICE = os.getenv("OPENARC_TEST_DEVICE", "CPU")
# fp16 weights run as fp32 on a CPU without bf16: d1-Omni-2B then peaks past 14 GB
FP16_MEMORY_GB = 20


def runs_bf16() -> bool:
    import openvino as ov

    return "BF16" in ov.Core().get_property("CPU", "OPTIMIZATION_CAPABILITIES")
_pipelines: dict = {}


def pipeline(name: str, fmt: str) -> D1Pipeline:
    folder = model_path(f"{name}-{fmt}")
    if not (folder / "openvino_language_model.xml").exists():
        pytest.skip(f"no export at {folder}")
    memory_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30
    if fmt == "fp16" and DEVICE.startswith("CPU") and memory_gb < FP16_MEMORY_GB and not runs_bf16():
        pytest.skip(f"fp16 on a CPU without bf16 needs about {FP16_MEMORY_GB} GB of memory, this machine has "
                    f"{memory_gb:.0f}")
    if (name, fmt) not in _pipelines:
        _pipelines.clear()  # one model in memory at a time: fp16 takes about 10 GB on a CPU without bf16
        gc.collect()
        _pipelines[(name, fmt)] = D1Pipeline(folder, DEVICE)
    return _pipelines[(name, fmt)]


def reference(name: str) -> dict:
    return json.loads((DATA / f"reference_answers_{name}.json").read_text())


def near_tie(reference_answer: dict, margin: float = 0.05) -> bool:
    """A choice whose fp32 top two options are within `margin`: one a low-bit format may flip."""
    first, second = sorted(reference_answer["probabilities"].values(), reverse=True)[:2]
    return first - second < margin


def answer(pipe: D1Pipeline, request: dict) -> dict:
    return pipe.system_one([SystemOneInput.model_validate(materialize(request))])[0]["answers"]


@pytest.mark.parametrize("fmt", list(TOLERANCE))
@pytest.mark.parametrize("name", NAMES)
def test_answers_match_d1_reference(name, fmt):
    pipe, tol = pipeline(name, fmt), TOLERANCE[fmt]
    cases = reference(name)["cases"]
    got = pipe.system_one([SystemOneInput.model_validate(materialize(c["request"])) for c in cases])
    same = total = 0
    for case, response in zip(cases, got):
        assert response["usage"]["input_tokens"] > 0 and response["usage"]["output_tokens"] == 0
        for question, want in case["response"]["answers"].items():
            have = response["answers"][question]
            assert set(have) == set(want), question  # the same fields, per answer type
            total += 1
            same += decision(have) == decision(want)
            for a, b in zip(probabilities(have), probabilities(want)):
                assert abs(a - b) <= tol["probability"], (question, have, want)
            if want.get("box") and have.get("box"):
                assert max(abs(have["box"][k] - want["box"][k]) for k in want["box"]) <= tol["edge"], question
    assert same >= tol["decisions"] * total, f"{same}/{total} decisions kept"


@pytest.mark.parametrize("fmt", list(TOLERANCE))
@pytest.mark.parametrize("name", NAMES)
def test_model_card_examples(name, fmt):
    pipe = pipeline(name, fmt)
    ticket = reference(name)["cases"][0]
    a = answer(pipe, ticket["request"])  # the model card's ticket
    assert a["refund"]["noul"] > 0.9
    # d1-Omni's fp32 team is a near tie (billing 0.505, shipping 0.478) that int4 may flip
    if not (fmt == "int4" and near_tie(ticket["response"]["answers"]["team"])):
        assert a["team"]["choice"] == "billing"
    assert a["topics"]["choices"] == ["billing", "delivery"]
    a = answer(pipe, reference(name)["cases"][1]["request"])  # the model card's invoice
    assert (a["payee"]["text"], a["total"]["number"], a["total"]["unit"], a["due"]["date"], a["vat"]["number"]) == (
        "ACME SA", 1234.5, "EUR", "2026-04-03", None)
    a = answer(pipe, reference(name)["cases"][2]["request"])  # a JSON state: values with their JSON Pointer
    assert (a["phone"]["text"], a["phone"]["path"]) == ("415-555-0142", "/customer/phone")
    a = answer(pipe, reference(name)["cases"][5]["request"])  # the shapes picture
    assert a["red"]["number"] == 2 and a["circles"]["count"] == 2 and a["color"]["choice"] == "blue"
    truth = {"top": 330 / 480, "bottom": 410 / 480, "left": 300 / 640, "right": 380 / 640}
    assert all(abs(a["square"]["box"][k] - v) < max(0.03, TOLERANCE[fmt]["edge"]) for k, v in truth.items())
    a = answer(pipe, reference(name)["cases"][6]["request"])  # the moving square
    assert a["direction"]["choice"] == "right" and a["color"]["choice"] == "green"
    if "Omni" in name:
        a = answer(pipe, reference(name)["cases"][7]["request"])  # the model card's three beeps
        assert a["beeps"]["number"] == 3 and a["speech"]["noul"] < 0.5


def test_server_answers_system_one_calls():
    """A d1 export through the server: loaded with /openarc/load, asked over /v1/systemone and its batch route."""
    folder = next((model_path(f"d1-2B-{fmt}") for fmt in ("int8", "int4", "fp16")
                   if (model_path(f"d1-2B-{fmt}") / "openvino_language_model.xml").exists()), None)
    if folder is None:
        pytest.skip("no d1-2B export")
    _pipelines.clear()
    gc.collect()
    from fastapi.testclient import TestClient

    from src.server.main import app

    with TestClient(app) as client:
        load = {"model_path": str(folder), "model_name": "d1-test", "model_type": "d1", "engine": "openvino",
                "device": DEVICE, "model_config_blocks": {"system_one_config": {"score_readout": "mean"}}}
        assert client.post("/openarc/load", json=load).status_code == 200
        for _ in range(120):
            status = client.get("/openarc/status").json()
            if any(m["model_name"] == "d1-test" and m["status"] == "loaded" for m in status["models"]):
                break
            time.sleep(1)
        ticket = reference("d1-2B")["cases"][0]["request"]
        response = client.post("/v1/systemone", json={"model": "d1-test", **ticket})
        assert response.status_code == 200, response.text
        body = response.json()
        assert body["model"] == "d1-test" and body["answers"]["team"]["choice"] == "billing"
        levels = body["answers"]["urgency"]["probabilities"]
        assert body["answers"]["urgency"]["score"] == pytest.approx(sum(int(k) * p for k, p in levels.items()))
        picture = "data:image/png;base64," + base64.b64encode((DATA / "shapes.png").read_bytes()).decode()
        response = client.post("/v1/systemone/batch", json={"model": "d1-test", "requests": [
            ticket, {"state": None, "images": [picture], "questions": {"n": {"type": "boxes", "instructions": "Every red circle."}}}]})
        assert response.status_code == 200 and response.json()["responses"][1]["answers"]["n"]["count"] == 2
        response = client.post("/v1/systemone", json={"model": "d1-test", "questions": {"b": {"type": "box", "instructions": "x"}}})
        assert response.status_code == 400
        assert client.post("/openarc/unload", json={"model_name": "d1-test"}).status_code == 200
