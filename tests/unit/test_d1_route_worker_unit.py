"""The System One routes (src/server/routes/systemone.py) and the d1 queue worker (src/server/worker_registry.py)."""

import asyncio
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

import src.server.routes.systemone as route
from src.server.schemas.modeling.contract_d1 import ScoreReadout, SystemOneBatchRequest
from src.server.schemas.registration import ModelType
from src.server.worker_registry import QueueWorker, WorkerPacket

NOUL = {"refund": {"type": "noul", "instructions": "Refund?"}}
ANSWERS = {"refund": {"type": "noul", "noul": 0.9}}


class FakeWorkers:
    def __init__(self, result=None, error=None):
        self.calls, self.result, self.error = [], result, error

    async def system_one(self, model, call):
        self.calls.append((model, call))
        if self.error:
            raise self.error
        return self.result or {"responses": [{"answers": ANSWERS, "usage": {"input_tokens": 12, "output_tokens": 0}}
                                             for _ in call.requests], "metrics": {}}


@pytest.fixture
def client(monkeypatch):
    def make(workers=None, model_type=ModelType.D1, blocks=None):
        record = SimpleNamespace(model_name="d1", model_type=model_type,
                                 model_config_blocks=blocks or {})
        monkeypatch.setattr(route, "_registry", SimpleNamespace(_models={"id": record}))
        monkeypatch.setattr(route, "_workers", workers or FakeWorkers())
        from fastapi import FastAPI

        app = FastAPI()
        app.include_router(route.router)
        return TestClient(app)
    return make


def test_systemone_answers_in_the_liquid_api_shape(client):
    response = client().post("/v1/systemone", json={"model": "d1", "state": "s", "questions": NOUL})
    assert response.status_code == 200
    assert response.json() == {"model": "d1", "answers": ANSWERS, "usage": {"input_tokens": 12, "output_tokens": 0}}


def test_batch_answers_each_request_in_order(client):
    response = client().post("/v1/systemone/batch", json={"model": "d1", "requests": [
        {"state": "a", "questions": NOUL}, {"state": "b", "questions": NOUL}]})
    assert response.status_code == 200
    body = response.json()
    assert body["model"] == "d1" and len(body["responses"]) == 2 and body["responses"][0]["answers"] == ANSWERS


def test_options_layer_request_over_config_over_default(client):
    workers = FakeWorkers()
    http = client(workers, blocks={"system_one_config": {"score_readout": "argmax", "set_size": 8}})
    http.post("/v1/systemone", json={"model": "d1", "state": "s", "questions": NOUL, "set_size": 2})
    call = workers.calls[-1][1]
    assert isinstance(call, SystemOneBatchRequest)
    assert (call.score_readout, call.set_size, call.abstain_below) == (ScoreReadout.ARGMAX, 2, None)
    http.post("/v1/systemone", json={"model": "d1", "state": "s", "questions": NOUL})
    assert workers.calls[-1][1].set_size == 8


def test_unknown_and_wrong_models_and_bad_requests_are_client_errors(client):
    assert client().post("/v1/systemone", json={"model": "other", "state": "s", "questions": NOUL}).status_code == 404
    response = client(model_type=ModelType.LLM).post("/v1/systemone", json={"model": "d1", "questions": NOUL})
    assert response.status_code == 400 and "not a d1" in response.json()["detail"]
    bad = client(FakeWorkers(error=ValueError("a box or boxes question reads exactly one picture")))
    response = bad.post("/v1/systemone", json={"model": "d1", "questions": {"b": {"type": "box", "instructions": "x"}}})
    assert response.status_code == 400 and "picture" in response.json()["detail"]
    response = client().post("/v1/systemone", json={"model": "d1", "questions": {"p": {"type": "spans", "instructions": "x"}}})
    assert response.status_code == 422


# --------------------------------------------------------------------------- #
# the queue worker
# --------------------------------------------------------------------------- #


class FakeD1:
    def __init__(self, fail=False):
        self.calls, self.fail = [], fail

    async def serve_async(self, calls):
        self.calls.append(len(calls))
        if self.fail:
            raise RuntimeError("graph failed")
        return [ValueError("bad request") if c.model == "bad" else {"responses": [{"n": i}], "metrics": {"k": 1}}
                for i, c in enumerate(calls)]


class FakeRegistry:
    def __init__(self):
        self.unloaded = []

    async def register_unload(self, name):
        self.unloaded.append(name)
        return True


def call(model="d1"):
    return SystemOneBatchRequest.model_validate({"model": model, "requests": [{"state": "s", "questions": NOUL}]})


def packet(loop, model="d1"):
    return WorkerPacket(request_id=model, id_model="d1", gen_config=call(model), result_future=loop.create_future())


def test_worker_answers_waiting_calls_together_and_fails_a_bad_one_alone():
    async def scenario():
        loop = asyncio.get_running_loop()
        model, registry, queue = FakeD1(), FakeRegistry(), asyncio.Queue()
        packets = [packet(loop), packet(loop, "bad"), packet(loop)]
        for p in packets:
            queue.put_nowait(p)
        queue.put_nowait(None)
        await QueueWorker.queue_worker_d1("d1", queue, model, registry)
        return model, registry, packets

    model, registry, packets = asyncio.run(scenario())
    assert model.calls == [3]  # three waiting calls, one engine call
    assert packets[0].result_future.result().response == [{"n": 0}]
    assert isinstance(packets[1].result_future.exception(), ValueError)
    assert packets[2].result_future.result().response == [{"n": 2}]
    assert registry.unloaded == []


def test_worker_failure_fails_every_call_and_unloads_the_model():
    async def scenario():
        loop = asyncio.get_running_loop()
        model, registry, queue = FakeD1(fail=True), FakeRegistry(), asyncio.Queue()
        packets = [packet(loop), packet(loop)]
        for p in packets:
            queue.put_nowait(p)
        await QueueWorker.queue_worker_d1("d1", queue, model, registry)
        await asyncio.sleep(0)
        return registry, packets

    registry, packets = asyncio.run(scenario())
    assert all(isinstance(p.result_future.exception(), RuntimeError) for p in packets)
    assert registry.unloaded == ["d1"]
