"""Unlimited-SVG: request parsing, image preparation, prompt ids, sampling, the pipeline's loop over fake compiled
models, the engine's async protocol, the worker and the export's rewritten forwards (against plain PyTorch)."""

import asyncio
import base64
import io
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import numpy as np
import pytest  # type: ignore[import]
import torch
import torch.nn.functional as F
from PIL import Image
from torch import nn

import src.server.routes.openai as openai_module
import src.server.worker_registry as worker_module
from src.engine.openvino.unlimited_svg import export as ex
from src.engine.openvino.unlimited_svg import prompt as prompts
from src.engine.openvino.unlimited_svg.pipeline import (
    Generation,
    Prepared,
    UnlimitedSVGPipeline,
)
from src.engine.openvino.unlimited_svg.sampling import Sampler
from src.engine.openvino.unlimited_svg.unlimited_svg import (
    OVUnlimitedSVG,
    UnlimitedSVGRequestError,
)
from src.server.model_registry import MODEL_CLASS_REGISTRY
from src.server.schemas.modeling.config_blocks import SAMPLER_MODEL_TYPES
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig
from src.server.schemas.registration import EngineType, ModelLoadConfig, ModelType
from src.server.schemas.requests_openai import OpenAIChatCompletionRequest


def _data_url(image: Image.Image, fmt: str = "PNG") -> str:
    buffer = io.BytesIO()
    image.save(buffer, format=fmt)
    return f"data:image/{fmt.lower()};base64," + base64.b64encode(buffer.getvalue()).decode()


IMAGE_URL = _data_url(Image.new("RGB", (8, 4), (255, 0, 0)))


def _user(*parts):
    return {"role": "user", "content": list(parts)}


def _image(url=IMAGE_URL):
    return {"type": "image_url", "image_url": {"url": url}}


def _text(text):
    return {"type": "text", "text": text}


# --------------------------------------------------------------------------- requests


def test_image_alone_gets_the_trained_prompt() -> None:
    prompt, image = prompts.request_from_messages([_user(_image())])
    assert prompt == "<image> SVG:"
    assert image.size == (8, 4)


def test_tagged_text_is_the_prompt_verbatim() -> None:
    # the model card's client sends exactly this
    prompt, _ = prompts.request_from_messages([_user(_image(), _text("<image> SVG:"))])
    assert prompt == "<image> SVG:"
    prompt, _ = prompts.request_from_messages([_user(_text("Logo: <image>\nSVG:"), _image())])
    assert prompt == "Logo: <image>\nSVG:"


def test_untagged_text_follows_the_image() -> None:
    prompt, _ = prompts.request_from_messages([_user(_text("  SVG: "), _image())])
    assert prompt == "<image> SVG:"
    prompt, _ = prompts.request_from_messages([_user(_image(), _text("Convert to SVG"))])
    assert prompt == "<image> Convert to SVG"


def test_only_the_last_user_message_counts() -> None:
    messages = [
        {"role": "system", "content": "You draw SVGs."},
        _user(_image(_data_url(Image.new("RGB", (2, 2))))),
        {"role": "assistant", "content": "<svg/>"},
        _user(_image()),
    ]
    _, image = prompts.request_from_messages(messages)
    assert image.size == (8, 4)


@pytest.mark.parametrize(
    "messages, match",
    [
        ([], "user message"),
        ([{"role": "system", "content": "hi"}], "user message"),
        ([_user(_text("draw a cat"))], "exactly one image per request, got 0"),
        ([_user(_image(), _image())], "exactly one image per request, got 2"),
        ([_user(_image(), _text("<image> and <image>"))], "2 <image> tags"),
        ([_user(_image("https://example.com/a.png"))], "base64 data URL"),
        ([_user(_image("data:image/png,rawbytes"))], "base64-encoded"),
        ([_user(_image("data:image/png;base64,bm90IGFuIGltYWdl"))], "could not be decoded"),
    ],
)
def test_requests_the_model_cannot_answer(messages, match) -> None:
    with pytest.raises(ValueError, match=match):
        prompts.request_from_messages(messages)


# --------------------------------------------------------------------------- image


def test_pixel_values_pad_centre_and_normalize() -> None:
    image = Image.new("RGB", (64, 32), (255, 0, 0))
    pixels = prompts.pixel_values(image, 64, (127, 127, 127), (0.5,) * 3, (0.5,) * 3)
    assert pixels.shape == (1, 3, 64, 64) and pixels.dtype == np.float32
    pad = (127 / 255 - 0.5) / 0.5
    np.testing.assert_allclose(pixels[0, :, 0, 0], [pad] * 3, atol=1e-6)  # top band is padding
    np.testing.assert_allclose(pixels[0, :, 32, 32], [1.0, -1.0, -1.0], atol=1e-6)  # the centre is the image


def test_transparency_is_white_not_black() -> None:
    image = Image.new("RGBA", (4, 4), (0, 0, 0, 0))
    pixels = prompts.pixel_values(image, 4, (127, 127, 127), (0.5,) * 3, (0.5,) * 3)
    np.testing.assert_allclose(pixels, 1.0)


def test_exif_orientation_is_applied() -> None:
    image = Image.new("RGB", (4, 2), (0, 255, 0))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90: displayed portrait
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", exif=exif)
    view = prompts.global_view(Image.open(io.BytesIO(buffer.getvalue())), 8, (127, 127, 127))
    # portrait: the padding is on the left and right
    assert view.getpixel((0, 4)) == (127, 127, 127)
    assert view.getpixel((4, 0)) != (127, 127, 127)


# --------------------------------------------------------------------------- prompt ids


def test_prompt_ids_match_the_reference_layout() -> None:
    vocab = {" SVG:": [125430, 28], "Logo: ": [7, 8], "": []}
    ids, start = prompts.prompt_ids(lambda text: vocab[text], "<image> SVG:", 128815, 5, 0)
    assert ids == [0] + [128815] * 5 + [125430, 28]
    assert start == 1
    ids, start = prompts.prompt_ids(lambda text: vocab[text], "Logo: <image>", 128815, 2, 0)
    assert ids == [0, 7, 8, 128815, 128815]
    assert start == 3


# --------------------------------------------------------------------------- sampling


def test_greedy_takes_the_argmax() -> None:
    assert Sampler(temperature=0)(np.array([0.1, 3.0, 2.0])) == 1


def test_repetition_penalty_covers_prompt_and_output() -> None:
    sampler = Sampler(temperature=0, repetition_penalty=2.0)
    sampler.observe_prompt([1])
    # 3.0 / 2 = 1.5 < 2.0
    assert sampler(np.array([0.0, 3.0, 2.0])) == 2
    sampler.observe(2)
    # token 1: 3.0 / 2 = 1.5, token 2: 2.0 / 2 = 1.0, token 0 unseen: 1.6
    assert sampler(np.array([1.6, 3.0, 2.0])) == 0


def test_frequency_and_presence_penalties_count_output_only() -> None:
    sampler = Sampler(temperature=0, frequency_penalty=1.0, presence_penalty=0.5)
    sampler.observe_prompt([0])
    logits = np.array([2.0, 1.9])
    assert sampler(logits) == 0
    sampler.observe(0)
    assert sampler(logits) == 1  # 2.0 - 1 - 0.5 < 1.9
    np.testing.assert_array_equal(logits, [2.0, 1.9])  # the caller's logits are not modified


def test_top_k_one_and_tiny_top_p_are_greedy() -> None:
    logits = np.array([0.0, 5.0, 4.9, 1.0])
    assert {Sampler(temperature=1.0, top_k=1, seed=s)(logits) for s in range(20)} == {1}
    assert {Sampler(temperature=1.0, top_p=0.01, seed=s)(logits) for s in range(20)} == {1}


def test_seeded_sampling_repeats() -> None:
    logits = np.zeros(50)
    first = [Sampler(temperature=1.0, seed=7)(logits) for _ in range(5)]
    assert first == [Sampler(temperature=1.0, seed=7)(logits) for _ in range(5)]
    assert len({Sampler(temperature=1.0, seed=s)(logits) for s in range(30)}) > 5


# --------------------------------------------------------------------------- pipeline


class _Request:
    def __init__(self, run):
        self.run, self.calls, self.output, self.resets = run, [], None, 0

    def infer(self, inputs):
        self.calls.append({k: np.array(v) for k, v in inputs.items()})
        self.output = self.run(inputs)

    def get_output_tensor(self, index):
        return SimpleNamespace(data=self.output)

    def get_tensor(self, name):
        return SimpleNamespace(data=self.output)

    def reset_state(self):
        self.resets += 1


VOCAB, DIM, IMAGE_ID, EOS = 16, 4, 9, 1


def _pipeline(script, image_tokens=3, max_positions=64):
    """A pipeline over fake parts: token t embeds as [t] * DIM, image tokens as 100 + i, and the language model's
    logits pick script[k] at its k-th call."""
    pipe = UnlimitedSVGPipeline.__new__(UnlimitedSVGPipeline)
    pipe.image_tokens, pipe.image_token_id = image_tokens, IMAGE_ID
    pipe.bos_token_id, pipe.eos_token_id, pipe.max_positions = 0, EOS, max_positions
    image = (100 + np.arange(image_tokens, dtype=np.float32))[None, :, None].repeat(DIM, axis=2)
    pipe._vision = _Request(lambda inputs: image)
    pipe._text = _Request(lambda inputs: np.asarray(inputs["input_ids"], np.float32)[..., None].repeat(DIM, axis=2))
    steps = iter(script)

    def language(inputs):
        logits = np.zeros((1, VOCAB), np.float32)
        logits[0, next(steps)] = 1.0
        return logits

    pipe._language = _Request(language)
    return pipe


def _prepared(image_tokens=3):
    ids = [0] + [IMAGE_ID] * image_tokens + [5, 6]
    return Prepared("<image> SVG:", ids, 1, np.zeros((1, 3, 8, 8), np.float32))


def test_generate_splices_the_image_and_walks_positions() -> None:
    pipe = _pipeline([4, 7, EOS])
    stats = Generation()
    tokens = list(pipe.generate(_prepared(), Sampler(), 10, stats=stats))
    assert tokens == [4, 7, EOS]
    assert stats.finish_reason == "stop" and stats.new_tokens == 3 and stats.input_tokens == 6
    prefill, *decode = pipe._language.calls
    np.testing.assert_array_equal(prefill["inputs_embeds"][0, :, 0], [0, 100, 101, 102, 5, 6])
    np.testing.assert_array_equal(prefill["position_ids"], [[0, 1, 2, 3, 4, 5]])
    assert [int(c["position_ids"][0, 0]) for c in decode] == [6, 7]
    assert [int(c["inputs_embeds"][0, 0, 0]) for c in decode] == [4, 7]
    assert pipe._language.resets == 1


def test_generate_stops_at_the_budget_and_the_context() -> None:
    stats = Generation()
    assert list(_pipeline([4] * 10).generate(_prepared(), Sampler(), 3, stats=stats)) == [4, 4, 4]
    assert stats.finish_reason == "length"
    # six prompt tokens in an eight-position context leave two
    assert len(list(_pipeline([4] * 10, max_positions=8).generate(_prepared(), Sampler(), 100))) == 2


def test_generate_stops_on_cancel() -> None:
    stats = Generation()
    calls = iter([False, True])
    tokens = list(_pipeline([4] * 10).generate(_prepared(), Sampler(), 10, lambda: next(calls), stats))
    assert tokens == [4] and stats.finish_reason == "cancelled"


def test_generate_checks_the_image_token_count() -> None:
    pipe = _pipeline([4], image_tokens=3)
    pipe.image_tokens = 4
    with pytest.raises(RuntimeError, match="gave 3 tokens"):
        list(pipe.generate(_prepared(4), Sampler(), 5))


def test_metrics_carry_usage_and_finish_reason() -> None:
    stats = Generation(input_tokens=1060, new_tokens=11, vision_s=1.0, ttft_s=3.0, decode_s=2.0, finish_reason="stop")
    metrics = UnlimitedSVGPipeline.metrics(None, stats)  # type: ignore[arg-type]
    assert metrics["input_token"] == 1060 and metrics["new_token"] == 11 and metrics["total_token"] == 1071
    assert metrics["finish_reason"] == "stop"
    assert metrics["decode_throughput (tokens/s)"] == 5.0
    assert metrics["prefill_throughput (tokens/s)"] == 530.0


# --------------------------------------------------------------------------- engine


class _FakePipeline:
    def __init__(self, tokens, block=None):
        self.tokens, self.block = tokens, block

    def prepare(self, messages):
        prompts.request_from_messages(messages)  # the real request rules
        return "prepared"

    def generate(self, prepared, sampler, max_new_tokens, cancelled, stats):
        stats.input_tokens = 10
        for token in self.tokens[:max_new_tokens]:
            if self.block is not None:
                self.block.wait(5)
            if cancelled():
                stats.finish_reason = "cancelled"
                return
            stats.new_tokens += 1
            yield token
        stats.finish_reason = "stop"

    def detokenizer(self):
        return lambda token: f"<{token}>"

    def metrics(self, stats):
        return {"input_token": stats.input_tokens, "new_token": stats.new_tokens, "finish_reason": stats.finish_reason}


def _engine(pipeline) -> OVUnlimitedSVG:
    engine = OVUnlimitedSVG(ModelLoadConfig(model_path="/m", model_name="svg", model_type=ModelType.UNLIMITED_SVG,
                                            engine=EngineType.OPENVINO, device="CPU"))
    engine.pipeline = pipeline
    return engine


def _config(**fields) -> OVGenAI_GenConfig:
    return OVGenAI_GenConfig(messages=[_user(_image())], temperature=0.0, **fields)


async def _collect(iterator):
    return [item async for item in iterator]


def test_engine_text_yields_metrics_then_the_whole_text() -> None:
    items = asyncio.run(_collect(_engine(_FakePipeline([3, 4])).generate_type(_config())))
    assert items[0]["new_token"] == 2 and items[0]["finish_reason"] == "stop"
    assert items[1] == "<3><4>"


def test_engine_stream_yields_pieces_then_metrics() -> None:
    items = asyncio.run(_collect(_engine(_FakePipeline([3, 4, 5])).generate_type(_config(stream=True))))
    assert items[:3] == ["<3>", "<4>", "<5>"]
    assert items[3]["new_token"] == 3 and items[3]["stream"] is True


def test_engine_rejects_requests_it_cannot_answer() -> None:
    engine = _engine(_FakePipeline([3]))
    for config in (
        OVGenAI_GenConfig(prompt="no messages"),
        _config(response_format={"type": "json_object"}),
        _config(tools=[{"type": "function", "function": {"name": "f"}}]),
        OVGenAI_GenConfig(messages=[_user(_text("no image"))]),
    ):
        with pytest.raises(UnlimitedSVGRequestError):
            asyncio.run(_collect(engine.generate_type(config)))
    assert issubclass(UnlimitedSVGRequestError, ValueError)  # the route's 400


def test_engine_cancel_stops_only_its_own_request() -> None:
    import threading

    gate = threading.Event()
    engine = _engine(_FakePipeline(list(range(100)), block=gate))

    async def run():
        stream = engine.generate_type(_config(stream=True, request_id="r1"))
        first = asyncio.create_task(stream.__anext__())
        while engine._active_request_id != "r1":  # generation has started
            await asyncio.sleep(0.01)
        assert await engine.cancel("other") is False
        assert await engine.cancel("r1") is True
        gate.set()
        rest = [await first] + [item async for item in stream]
        return rest

    items = asyncio.run(run())
    assert items[-1]["finish_reason"] == "cancelled"
    assert len(items) < 100


def test_engine_stops_generating_when_the_consumer_leaves() -> None:
    engine = _engine(_FakePipeline(list(range(10_000))))

    async def run():
        stream = engine.generate_type(_config(stream=True, request_id="r2"))
        await stream.__anext__()
        await stream.aclose()

    asyncio.run(run())
    assert engine._cancel.is_set() and engine._active_request_id is None


# --------------------------------------------------------------------------- server


def test_registered_as_an_openvino_chat_model() -> None:
    assert MODEL_CLASS_REGISTRY[(EngineType.OPENVINO, ModelType.UNLIMITED_SVG)].endswith("OVUnlimitedSVG")
    assert "unlimited_svg" in SAMPLER_MODEL_TYPES


def test_worker_fails_a_bad_request_without_unloading() -> None:
    class BadImage:
        async def generate_type(self, config):
            raise UnlimitedSVGRequestError("Unlimited-SVG takes exactly one image per request, got 0")
            yield  # pragma: no cover

    async def run(stream):
        queue = asyncio.Queue() if stream else None
        packet = worker_module.WorkerPacket(request_id="r", id_model="svg", gen_config=_config(stream=stream),
                                            stream_queue=queue)
        done = await worker_module.InferWorker.infer_unlimited_svg(packet, BadImage())  # type: ignore[arg-type]
        items = [] if queue is None else [queue.get_nowait() for _ in range(queue.qsize())]
        return done, items

    for stream in (False, True):
        done, items = asyncio.run(run(stream))
        assert done.error is None and isinstance(done.request_error, UnlimitedSVGRequestError)
        if stream:
            assert items == [{"error": "Unlimited-SVG takes exactly one image per request, got 0"}, None]

    async def commit():
        registry = MagicMock()
        registry.register_unload = AsyncMock()
        fut = asyncio.get_running_loop().create_future()
        packet = worker_module.WorkerPacket(request_id="r", id_model="svg", gen_config=_config(), result_future=fut)
        packet.request_error = UnlimitedSVGRequestError("no image")
        assert worker_module._commit_completed_packet(packet, packet, "svg", registry) is False
        await asyncio.sleep(0)
        registry.register_unload.assert_not_called()
        with pytest.raises(UnlimitedSVGRequestError):
            fut.result()

    asyncio.run(commit())


def test_worker_streams_text_then_metrics() -> None:
    async def run():
        queue: asyncio.Queue = asyncio.Queue()
        packet = worker_module.WorkerPacket(request_id="r", id_model="svg", gen_config=_config(stream=True),
                                            stream_queue=queue)
        done = await worker_module.InferWorker.infer_unlimited_svg(packet, _engine(_FakePipeline([3, 4])))
        return done, [queue.get_nowait() for _ in range(queue.qsize())]

    done, items = asyncio.run(run())
    assert items[:2] == ["<3>", "<4>"] and items[2]["metrics"]["new_token"] == 2 and items[3] is None
    assert done.response == "<3><4>"


def test_chat_queue_serves_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    class Dummy:
        pass

    monkeypatch.setattr(worker_module, "OVUnlimitedSVG", Dummy)
    record = SimpleNamespace(model_name="svg", model_type=ModelType.UNLIMITED_SVG, model_instance=Dummy())
    workers = worker_module.WorkerRegistry(MagicMock())

    async def run():
        await workers._on_model_loaded(record)  # type: ignore[arg-type]
        queue = workers._get_model_queue("svg")
        await workers._on_model_unloaded(record)  # type: ignore[arg-type]
        return queue

    assert isinstance(asyncio.run(run()), asyncio.Queue)
    with pytest.raises(ValueError):
        workers._get_model_queue("svg")


@pytest.mark.parametrize("engine_reason, expected", [("length", "length"), ("stop", "stop"), (None, "stop")])
def test_chat_route_reports_a_token_budget_stop(monkeypatch: pytest.MonkeyPatch, engine_reason, expected) -> None:
    metrics = {"input_token": 1060, "new_token": 5}
    if engine_reason:
        metrics["finish_reason"] = engine_reason
    generate = AsyncMock(return_value={"text": "<svg", "metrics": metrics})
    monkeypatch.setattr(openai_module, "_workers", SimpleNamespace(generate=generate))
    request = OpenAIChatCompletionRequest(model="svg", messages=[_user(_image())])
    response = asyncio.run(openai_module.openai_chat_completions(request, MagicMock()))
    assert response["choices"][0]["finish_reason"] == expected
    assert response["usage"] == {"prompt_tokens": 1060, "completion_tokens": 5, "total_tokens": 1065}


# --------------------------------------------------------------------------- export forwards


def _reference_rel_pos_attention(attn, x, rel_h, rel_w):
    """deepencoder's Attention with add_decomposed_rel_pos: the dense bias the folded form avoids."""
    b, h, w, _ = x.shape
    qkv = attn.qkv(x).reshape(b, h * w, 3, attn.num_heads, -1).permute(2, 0, 3, 1, 4)
    q, k, v = qkv.reshape(3, b * attn.num_heads, h * w, -1).unbind(0)
    dim = q.shape[-1]
    scores = (q * dim ** -0.5) @ k.transpose(-2, -1)
    r_q = q.reshape(-1, h, w, dim)
    bias_h = torch.einsum("bhwc,hkc->bhwk", r_q, rel_h)
    bias_w = torch.einsum("bhwc,wkc->bhwk", r_q, rel_w)
    scores = (scores.view(-1, h, w, h, w) + bias_h[:, :, :, :, None] + bias_w[:, :, :, None, :]).view(-1, h * w, h * w)
    out = (scores.softmax(dim=-1) @ v).view(b, attn.num_heads, h, w, -1).permute(0, 2, 3, 1, 4).reshape(b, h, w, -1)
    return attn.proj(out)


def test_folded_relative_position_attention_is_exact() -> None:
    torch.manual_seed(0)
    heads, dim, h, w = 2, 16, 3, 5
    attn = SimpleNamespace(num_heads=heads, qkv=nn.Linear(dim, 3 * dim), proj=nn.Linear(dim, dim))
    x = torch.randn(1, h, w, dim)
    rel_h, rel_w = torch.randn(h, h, dim // heads), torch.randn(w, w, dim // heads)
    with torch.no_grad():
        got = ex.rel_pos_attention(attn, x, rel_h, rel_w, ex.FoldedAttention((dim // heads) ** -0.5))
        want = _reference_rel_pos_attention(attn, x, rel_h, rel_w)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_batched_experts_match_the_routed_loop() -> None:
    torch.manual_seed(0)
    dim, inter, n_experts, tokens, top_k = 8, 6, 5, 4, 2

    class Expert(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj, self.up_proj = nn.Linear(dim, inter, bias=False), nn.Linear(dim, inter, bias=False)
            self.down_proj = nn.Linear(inter, dim, bias=False)
            self.act_fn = nn.SiLU()

        def forward(self, x):
            return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))

    experts = nn.ModuleList([Expert() for _ in range(n_experts)])
    batched = ex.Experts(SimpleNamespace(experts=experts))
    # f16 and unregistered: OpenVINO's 16-bit patch would cast buffers to f32
    assert batched.gate.dtype == torch.float16 and not dict(batched.named_buffers())
    batched.gate, batched.up, batched.down = batched.gate.float(), batched.up.float(), batched.down.float()
    for expert in experts:  # the reference at the stacks' f16 precision
        for linear in (expert.gate_proj, expert.up_proj, expert.down_proj):
            linear.weight.data = linear.weight.data.half().float()
    hidden = torch.randn(tokens, dim)
    weights, index = torch.rand(tokens, top_k), torch.stack([torch.randperm(n_experts)[:top_k] for _ in range(tokens)])
    with torch.no_grad():
        got = batched(hidden, index, weights)
        want = torch.stack([sum(weights[t, j] * experts[int(index[t, j])](hidden[t]) for j in range(top_k))
                            for t in range(tokens)])
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_experts_require_swiglu() -> None:
    expert = SimpleNamespace(gate_proj=nn.Linear(4, 3, bias=False), up_proj=nn.Linear(4, 3, bias=False),
                             down_proj=nn.Linear(3, 4, bias=False), act_fn=F.gelu)
    with pytest.raises(ValueError, match="not SiLU"):
        ex.Experts(SimpleNamespace(experts=[expert]))
