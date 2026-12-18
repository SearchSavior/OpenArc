"""OV_VLM engine (genai-free VLM path) with a stand-in pipeline: request handling, streaming, errors, routing."""

import asyncio
import base64
import io
import threading
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from PIL import Image

import src.server.worker_registry as worker_module
from src.engine.openvino import engine as engine_module
from src.engine.openvino.engine import OV_VLM, parse_messages
from src.engine.openvino.errors import VisionInputError
from src.engine.openvino.model_desc import ArcModelDesc, UnsupportedModelError
from src.engine.openvino.pipeline import GenerationResult, PerfMetrics
from src.engine.openvino.postprocess.parser import HermesParser, OutputFormat
from src.engine.openvino.text.vocab import Vocab
from src.engine.openvino.kv_cache import ContextLengthError, generation_limit
from src.engine.openvino.preprocess.prepared import PreparedPrompt
from src.engine.openvino.text.tokenizer import Tokenizer
from src.engine.openvino.sampler import GenerationConfig
from src.server.model_registry import MODEL_CLASS_REGISTRY
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig
from src.server.schemas.registration import EngineType, ModelLoadConfig, ModelType
from src.server.utils.structured_output import ResponseFormatError


def _data_url(color=(255, 0, 0), size=(8, 6)):
    buffer = io.BytesIO()
    Image.new("RGB", size, color).save(buffer, "PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


# ------------------------------------------------------------------------------------------- message parsing
def test_parse_messages_keeps_media_order_and_templates_placeholders():
    messages = [
        {"role": "system", "content": "be brief"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {"type": "image_url", "image_url": {"url": _data_url((1, 2, 3))}},
                {"type": "video", "video": [_data_url(), {"url": _data_url()}], "fps": 4},
                {"type": "image_url", "image_url": _data_url((9, 9, 9))},
            ],
        },
        {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "function": {"name": "f", "arguments": "{\"a\": 1}"}}]},
    ]
    rendered, images, videos = parse_messages(messages)
    assert rendered[0]["content"] == "be brief"
    assert [p["type"] for p in rendered[1]["content"]] == ["text", "image", "video", "image"]
    assert [im.getpixel((0, 0)) for im in images] == [(1, 2, 3), (9, 9, 9)]
    assert len(videos) == 1 and len(videos[0]) == 2
    assert videos[0].fps == 4.0 and videos[0].frames_indices == [0, 1]
    assert rendered[2]["tool_calls"][0]["function"]["arguments"] == {"a": 1}


@pytest.mark.parametrize(
    "item",
    [
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,not-an-image"}},
        {"type": "video", "video": []},
        {"type": "video", "video": "data:image/png;base64,xx"},
    ],
)
def test_parse_messages_rejects_bad_media(item):
    with pytest.raises(VisionInputError):
        parse_messages([{"role": "user", "content": [item]}])


# ------------------------------------------------------------------------------------------- engine with a stub
VOCAB = ["?", "Hel", "lo", "!", "<think>", "</think>", "<tool_call>", "</tool_call>", "{", '"name"', ":", '"f"', ",", '"arguments"', "{}", "}"]


def _tokenizer() -> Tokenizer:
    """A real ``tokenizers`` tokenizer (word level, fused decoding) with the Hermes boundary tokens added."""
    from tokenizers import Tokenizer as HFTokenizer
    from tokenizers import decoders, models

    tok = HFTokenizer(models.WordLevel({t: i for i, t in enumerate(VOCAB)}, unk_token="?"))
    tok.decoder = decoders.Fuse()
    tok.add_special_tokens(["<think>", "</think>"])
    tok.add_tokens(["<tool_call>", "</tool_call>"])
    tokenizer = Tokenizer(tok)
    StubVocab.verify(tokenizer)
    return tokenizer


class StubVocab(Vocab):
    """The Hermes boundaries of ``VOCAB``, as an architecture enum."""

    THINK_OPEN = 4, "<think>"
    THINK_CLOSE = 5, "</think>"
    TOOL_CALL_OPEN = 6, "<tool_call>"
    TOOL_CALL_CLOSE = 7, "</tool_call>"


IDS = {t: i for i, t in enumerate(VOCAB)}
TOOL = [IDS[t] for t in ["<tool_call>", "{", '"name"', ":", '"f"', ",", '"arguments"', ":", "{}", "}", "</tool_call>"]]


class StubPipeline:
    """Records what the engine hands to VLMPipeline and replays a fixed token stream."""

    def __init__(self, tokens, fail=None, finish="length", gate=False, max_model_len=64):
        self.tokens = tokens
        self.max_model_len = max_model_len
        self.fail = fail
        self.finish = finish
        self.cancelled = False
        # With a gate, generation pauses after the first token until cancel() is called (deterministic cancel tests).
        self.gate = threading.Event() if gate else None
        self.seen = {}
        self.tokenizer = _tokenizer()

    def prepare(self, messages, images=(), videos=(), tools=None, **kwargs):
        self.seen["prepare"] = (messages, list(images), list(videos), tools, kwargs)
        return PreparedPrompt([1, 2, 3, 4, 5])

    def prepare_text(self, text, images=(), videos=()):
        self.seen["prepare_text"] = text
        return PreparedPrompt([1, 2])

    def prepare_ids(self, ids):
        self.seen["prepare_ids"] = list(ids)
        return PreparedPrompt(ids)

    def generation_config(self, **overrides):
        config = GenerationConfig(do_sample=True)
        for key, value in overrides.items():
            if value is not None:
                setattr(config, key, value)
        return config

    def generation_limit(self, prepared, config):
        return generation_limit(len(prepared.input_ids), config.max_new_tokens, self.max_model_len)

    def generate(self, prepared, config, on_token=None):
        self.seen["generate"] = (prepared, config)
        if self.fail is not None:
            raise self.fail
        metrics = PerfMetrics(num_input_tokens=len(prepared), ttft_s=0.5, generate_s=1.0, decode_step_s=[0.1, 0.1])
        emitted = []
        for token in self.tokens:
            if self.cancelled:
                return GenerationResult(emitted, "cancelled", metrics)
            emitted.append(token)
            metrics.num_generated_tokens += 1
            if on_token is not None and on_token(token):
                return GenerationResult(emitted, "stop", metrics)
            if self.gate is not None and len(emitted) == 1:
                assert self.gate.wait(10), "cancel() never came"
        return GenerationResult(emitted, self.finish, metrics)

    def cancel(self):
        self.cancelled = True
        if self.gate is not None:
            self.gate.set()

    def release(self):
        self.released = True


def _engine(tokens=(1, 2, 3), fail=None, finish="length", gate=False, max_model_len=64):
    load = ModelLoadConfig(model_path="/x", model_name="m", model_type=ModelType.QWEN3_VL, engine=EngineType.OPENVINO, device="CPU")
    engine = OV_VLM(load)
    engine.pipeline = StubPipeline(list(tokens), fail, finish, gate, max_model_len)
    engine.output_format = OutputFormat(engine.pipeline.tokenizer, StubVocab, HermesParser)
    return engine


async def _collect(it):
    return [item async for item in it]


def _deltas(items):
    return [d for item in items if "chat_delta" in item for d in item["chat_delta"]]


def test_generate_text_from_messages_with_media():
    engine = _engine()
    content = [{"type": "image_url", "image_url": {"url": _data_url()}}, {"type": "text", "text": "hi"}]
    tools = [{"type": "function", "function": {"name": "f", "parameters": {}}}]
    config = OVGenAI_GenConfig(messages=[{"role": "user", "content": content}], max_tokens=7, temperature=0.0, top_k=5, seed=3,
                               tools=tools, chat_template_kwargs={"enable_thinking": False})
    metrics, result = asyncio.run(_collect(engine.generate_type(config)))
    assert result == {"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "length"}
    assert metrics["input_token"] == 5 and metrics["new_token"] == 3 and metrics["stream"] is False
    assert metrics["tpot (ms)"] == pytest.approx(100.0)
    messages, images, videos, seen_tools, kwargs = engine.pipeline.seen["prepare"]
    assert kwargs == {"enable_thinking": False} and seen_tools == tools
    assert messages[0]["content"][0] == {"type": "image"}
    assert len(images) == 1 and videos == []
    _, gen = engine.pipeline.seen["generate"]
    assert gen.max_new_tokens == 7 and gen.top_k == 5 and gen.rng_seed == 3
    assert gen.do_sample is False  # temperature 0 is greedy, OpenAI style


def test_non_stream_message_has_reasoning_content_and_tool_calls():
    tokens = [IDS["<think>"], IDS["Hel"], IDS["</think>"], IDS["lo"]] + TOOL
    _, result = asyncio.run(_collect(_engine(tokens, finish="stop").generate_type(OVGenAI_GenConfig(prompt="p"))))
    message = result["message"]
    assert message["reasoning_content"] == "Hel" and message["content"] == "lo"
    assert [(c["function"]["name"], c["function"]["arguments"]) for c in message["tool_calls"]] == [("f", "{}")]
    assert result["finish_reason"] == "tool_calls"


def test_input_ids_are_used_verbatim():
    engine = _engine()
    asyncio.run(_collect(engine.generate_type(OVGenAI_GenConfig(input_ids=[42, 43, 44], max_tokens=2))))
    prepared, _ = engine.pipeline.seen["generate"]
    assert prepared.input_ids.tolist() == [42, 43, 44]
    assert "prepare" not in engine.pipeline.seen and "prepare_text" not in engine.pipeline.seen


def test_stream_yields_parsed_deltas_then_metrics():
    tokens = [IDS["<think>"], IDS["Hel"], IDS["</think>"], IDS["lo"], IDS["!"]] + TOOL
    items = asyncio.run(_collect(_engine(tokens, finish="stop").generate_type(OVGenAI_GenConfig(prompt="p", stream=True, stream_chunk_tokens=1))))
    deltas = _deltas(items)
    assert "".join(d.get("reasoning_content", "") for d in deltas) == "Hel"
    assert "".join(d.get("content", "") for d in deltas) == "lo!"
    calls = [c for d in deltas for c in d.get("tool_calls", [])]
    assert len(calls) == 1 and calls[0]["index"] == 0 and calls[0]["function"]["name"] == "f"
    assert not any(isinstance(i, str) for i in items)
    assert items[-1]["new_token"] == len(tokens) and items[-1]["stream_chunk_tokens"] == 1


def test_stream_surfaces_generation_errors():
    engine = _engine(fail=VisionInputError("2 image tags for 1 image"))
    with pytest.raises(VisionInputError):
        asyncio.run(_collect(engine.generate_type(OVGenAI_GenConfig(prompt="p", stream=True))))


def test_cancel_stops_the_active_stream():
    engine = _engine(tokens=list(range(1, 4)) * 50, gate=True)

    async def run():
        items = []
        async for item in engine.generate_type(OVGenAI_GenConfig(prompt="p", stream=True, request_id="r")):
            items.append(item)
            if len(items) == 1:
                assert await engine.cancel("r")
                assert not await engine.cancel("other")
        return items

    items = asyncio.run(run())
    assert items[-1]["new_token"] == 1


def test_structured_output_is_rejected_as_bad_request():
    engine = _engine()
    config = OVGenAI_GenConfig(prompt="p", response_format={"type": "json_object"})
    with pytest.raises(ResponseFormatError):
        asyncio.run(_collect(engine.generate_type(config)))
    asyncio.run(_collect(engine.generate_type(OVGenAI_GenConfig(prompt="p", response_format={"type": "text"}))))


def test_unload_releases_pipeline():
    engine = _engine()
    pipeline = engine.pipeline
    registry = SimpleNamespace(register_unload=AsyncMock(return_value=True))
    assert asyncio.run(engine.unload_model(registry, "m"))
    assert pipeline.released and engine.pipeline is None and engine.output_format is None


# ------------------------------------------------------------------------------------------- server wiring
def test_openvino_vlm_route_is_registered():
    assert MODEL_CLASS_REGISTRY[(EngineType.OPENVINO, ModelType.GEMMA4)] == "src.engine.openvino.engine.OV_VLM"
    assert (EngineType.OPENVINO, ModelType.VLM) not in MODEL_CLASS_REGISTRY  # the openvino engine registers by model
    assert MODEL_CLASS_REGISTRY[(EngineType.OV_GENAI, ModelType.VLM)] == "src.engine.ov_genai.vlm.OVGenAI_VLM"


@pytest.mark.parametrize(
    "error", [VisionInputError("bad image"), ContextLengthError("Input length (9) exceeds model's maximum context length (8)."), ResponseFormatError("bad format")]
)
def test_bad_vlm_request_fails_the_request_not_the_model(error):
    engine = _engine(fail=error)

    async def run():
        queue = asyncio.Queue()
        packet = worker_module.WorkerPacket(request_id="r", id_model="m", gen_config=OVGenAI_GenConfig(prompt="p", stream=True), stream_queue=queue)
        done = await worker_module.InferWorker.infer_vlm(packet, engine)
        drained = []
        while not queue.empty():
            drained.append(queue.get_nowait())
        return done, drained

    done, drained = asyncio.run(run())
    assert done.request_error is error and done.error is None
    assert drained == [{"error": str(error)}, None]


def test_runtime_failure_still_marks_inference_error():
    engine = _engine(fail=RuntimeError("device lost"))
    packet = worker_module.WorkerPacket(request_id="r", id_model="m", gen_config=OVGenAI_GenConfig(prompt="p"))
    done = asyncio.run(worker_module.InferWorker.infer_vlm(packet, engine))
    assert isinstance(done.error, RuntimeError) and done.request_error is None


def _load(monkeypatch, scheduler_config=None, model_type=ModelType.GEMMA4, **fields):
    created = {}

    class FakePipeline:
        max_model_len = 1234

        def __init__(self, path, desc, device, properties, prefill_chunk=None, max_model_len=None):
            created.update(path=path, desc=desc, device=device, properties=properties, prefill_chunk=prefill_chunk, max_model_len=max_model_len)
            self.tokenizer = "tok"

    monkeypatch.setattr(engine_module, "VLMPipeline", FakePipeline)
    monkeypatch.setattr(engine_module, "OutputFormat", lambda tokenizer, vocab, parser: ("format", tokenizer, vocab, parser))
    load = ModelLoadConfig(
        model_path="/m", model_name="m", model_type=model_type, engine=EngineType.OPENVINO, device="GPU",
        runtime_config={"KV_CACHE_PRECISION": "u8"}, cache_dir="/cache", scheduler_config=scheduler_config, **fields,
    )
    engine = OV_VLM(load)
    engine.load_model(load)
    return engine, created


def test_load_model_maps_settings(monkeypatch):
    engine, created = _load(monkeypatch, {"max_num_batched_tokens": 256}, max_model_len="32k")
    gemma = ArcModelDesc.Gemma4ForConditionalGeneration
    assert created == {
        "path": "/m", "desc": gemma, "device": "GPU", "properties": {"KV_CACHE_PRECISION": "u8", "CACHE_DIR": "/cache"},
        "prefill_chunk": 256, "max_model_len": "32k",
    }
    assert engine.output_format == ("format", "tok", gemma.vocab, gemma.parser)


def test_the_registered_model_type_selects_the_definition(monkeypatch):
    engine, created = _load(monkeypatch, model_type=ModelType.QWEN4_MOE)
    assert created["desc"] is ArcModelDesc.Qwen4MoeForConditionalGeneration


def test_a_model_type_the_engine_does_not_define_fails_the_load(monkeypatch):
    with pytest.raises(UnsupportedModelError, match="'vlm' is not a model type the openvino engine defines"):
        _load(monkeypatch, model_type=ModelType.VLM)


@pytest.mark.parametrize("value", [None, 4096, "32k", "auto", -1])
def test_max_model_len_reaches_the_pipeline(monkeypatch, value):
    _, created = _load(monkeypatch, max_model_len=value)
    assert created["max_model_len"] == value


def test_unsupported_scheduler_knobs_are_reported(monkeypatch, caplog):
    """The cache is sized by max_model_len; GenAI's pool knobs mean nothing here."""
    with caplog.at_level("WARNING"):
        _load(monkeypatch, {"cache_size": 3, "num_kv_blocks": 10, "enable_prefix_caching": True, "max_num_seqs": 4})
    for knob in ("cache_size", "num_kv_blocks", "enable_prefix_caching", "max_num_seqs"):
        assert f"scheduler_config.{knob} is not supported" in caplog.text


def test_unset_max_tokens_takes_what_the_context_leaves():
    """vLLM: a request without max_tokens may generate up to max_model_len - prompt; the contract's own default
    (16384) is not a request."""
    engine = _engine()
    assert engine.create_generation_config(OVGenAI_GenConfig(messages=[{"role": "user", "content": "hi"}])).max_new_tokens is None
    asked = OVGenAI_GenConfig(messages=[{"role": "user", "content": "hi"}], max_tokens=7)
    assert engine.create_generation_config(asked).max_new_tokens == 7


@pytest.mark.parametrize("stream", [False, True])
def test_a_prompt_past_max_model_len_is_refused_before_generation(stream):
    engine = _engine(max_model_len=5)
    config = OVGenAI_GenConfig(input_ids=[1, 2, 3, 4, 5], stream=stream)
    with pytest.raises(ContextLengthError, match=r"Input length \(5\) exceeds model's maximum context length \(5\)"):
        asyncio.run(_collect(engine.generate_type(config)))
    assert "generate" not in engine.pipeline.seen


def test_worker_keeps_the_engine_parsed_message():
    engine = _engine()
    packet = worker_module.WorkerPacket(request_id="r", id_model="m", gen_config=OVGenAI_GenConfig(prompt="p"))
    done = asyncio.run(worker_module.InferWorker.infer_vlm(packet, engine))
    assert done.message == {"message": {"role": "assistant", "content": "Hello!"}, "finish_reason": "length"}
    assert done.metrics["new_token"] == 3 and done.error is None
