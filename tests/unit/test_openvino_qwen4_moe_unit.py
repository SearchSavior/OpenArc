"""Unit tests for the pure-OpenVINO Qwen4-MoE engine (src/engine/openvino/qwen4_moe).

None of these need a model: preprocessing math, the sampler and the engine's request handling run on small
synthetic inputs and a fake pipeline. ``OPENARC_QWEN4_MOE_TEST_MODEL`` (a qwen4_moe Hugging Face checkpoint
folder) enables the end-to-end test at the bottom.
"""

import asyncio
import base64
import json
import os
from io import BytesIO
from types import SimpleNamespace
from typing import Any, List

import numpy as np
import pytest  # type: ignore[import]
from PIL import Image

import src.engine.openvino.qwen4_moe.engine as engine_module
from src.engine.openvino.qwen4_moe.engine import (
    OV_Qwen4MoeVLM,
    PreparedRequest,
    TextStreamer,
    TokenizerAdapter,
    is_qwen4_moe_checkpoint,
)
from src.engine.openvino.qwen4_moe.pipeline import (
    GenerationConfig,
    GenerationResult,
    PerfMetrics,
    Sampler,
    _streamer_stops,
)
from src.engine.openvino.qwen4_moe.processing import (
    IMAGE_PAD,
    IMAGE_TAG,
    VIDEO_PAD,
    VIDEO_TAG,
    VISION_END,
    VISION_START,
    Qwen4MoeProcessor,
    VisionItem,
)
from src.engine.vision import VisionInputError
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import OVGenAI_GenConfig, SchedulerConfigSchema
from src.server.schemas.registration import EngineType, ModelLoadConfig, ModelType

IMAGE_ID, VIDEO_ID = 248056, 248057


# ------------------------------------------------------------------------------------------------ helpers
def _processor(side: int = 8, merge: int = 2) -> Qwen4MoeProcessor:
    vision = SimpleNamespace(
        spatial_merge_size=merge,
        temporal_patch_size=2,
        num_position_embeddings=side * side,
        head_dim=16,
        rope_theta=10000.0,
    )
    config = SimpleNamespace(vision=vision, image_token_id=IMAGE_ID, video_token_id=VIDEO_ID)
    return Qwen4MoeProcessor("/nonexistent", config=config, tokenizer=object())


def _item(kind: str, grid, indices=None, fps=None) -> VisionItem:
    t, h, w = grid
    return VisionItem(kind, np.zeros((t * h * w, 4), np.float32), tuple(grid), list(indices or []), fps)


def _png_data_url(color=(255, 0, 0), size=(8, 6)) -> str:
    buffer = BytesIO()
    Image.new("RGB", size, color).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode()


class FakeTokenizer:
    """Character-level tokenizer: id = ord(char)."""

    def apply_chat_template(self, messages, tokenize=False, tools=None, add_generation_prompt=True, **kwargs):
        text = "".join(f"<{m['role']}>{m['content']}" for m in messages)
        return text + ("<assistant>" if add_generation_prompt else "")

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(int(i)) for i in ids)

    def __call__(self, text, add_special_tokens=False):
        return {"input_ids": [ord(c) for c in text]}


class FakePipeline:
    def __init__(self, text="hello", stop_ids=(0,)):
        self.tokenizer = FakeTokenizer()
        self.generation_config = GenerationConfig(do_sample=True, stop_token_ids=set(stop_ids))
        self.text = text
        self.calls: List[Any] = []
        self.preprocessed: List[Any] = []
        self.released = False
        self.lm = SimpleNamespace(block_size=32, max_cache_tokens=None)

    def preprocess(self, images, videos, video_fps):
        self.preprocessed.append((images, videos, video_fps))
        return [_item("image", (1, 4, 4)) for _ in images], [_item("video", (1, 4, 4), [0, 1]) for _ in videos]

    def generate(self, prompt, images, videos, generation, streamer=None, preprocess_ms=0.0):
        self.calls.append(SimpleNamespace(prompt=prompt, images=images, videos=videos, generation=generation))
        for char in self.text:
            if streamer is not None and streamer.write(ord(char)):
                break
        if streamer is not None and hasattr(streamer, "end"):
            streamer.end()
        perf = PerfMetrics(num_input_tokens=10, num_generated_tokens=len(self.text), ttft_ms=20.0, preprocess_ms=preprocess_ms)
        perf.token_times_ms = [5.0] * len(self.text)
        return GenerationResult(self.text, [ord(c) for c in self.text], "stop", perf)

    def release(self):
        self.released = True


def _engine(pipeline=None) -> OV_Qwen4MoeVLM:
    config = ModelLoadConfig(
        model_path="/models/q4", model_name="q4", model_type=ModelType.VLM, engine=EngineType.OPENVINO, device="CPU"
    )
    engine = OV_Qwen4MoeVLM(config)
    engine.pipeline = pipeline or FakePipeline()
    engine.tokenizer = engine.pipeline.tokenizer
    engine._tokenizer_adapter = TokenizerAdapter(engine.tokenizer)
    return engine


# ------------------------------------------------------------------------------------------------ processing
def test_text_only_positions_count_tokens() -> None:
    positions, delta = _processor().position_ids(np.arange(7), [])
    assert positions.shape == (4, 7)
    assert all((row == np.arange(7)).all() for row in positions)
    assert delta == 0


def test_image_positions_follow_the_merged_grid() -> None:
    proc = _processor()
    # 2 text tokens, a 1x4x6 image (merge 2 -> 2x3 = 6 tokens), 2 text tokens
    ids = np.array([1, 2] + [IMAGE_ID] * 6 + [3, 4])
    positions, delta = proc.position_ids(ids, [_item("image", (1, 4, 6))])
    assert positions[0].tolist() == list(range(10))
    assert positions[1].tolist() == [0, 1, 2, 2, 2, 2, 2, 2, 5, 6]
    assert positions[2].tolist() == [0, 1, 2, 2, 2, 3, 3, 3, 5, 6]
    assert positions[3].tolist() == [0, 1, 2, 3, 4, 2, 3, 4, 5, 6]
    # the run advances the position by max(gh, gw) = 3 instead of 6 tokens
    assert delta == 7 - 10


def test_video_positions_one_grid_per_frame() -> None:
    proc = _processor()
    run = [VIDEO_ID] * 4  # 1x4x4 frame -> 2x2 tokens
    ids = np.array([9] + run + [7, 7] + run)
    positions, delta = proc.position_ids(ids, [_item("video", (2, 4, 4), [0, 1, 2, 3])])
    assert positions[1, 1:5].tolist() == [1, 1, 1, 1]
    assert positions[2, 1:5].tolist() == [1, 1, 2, 2]
    assert positions[3, 1:5].tolist() == [1, 2, 1, 2]
    assert positions[1:, 5:7].tolist() == [[3, 4]] * 3
    assert positions[3, 7:11].tolist() == [5, 6, 5, 6]
    assert delta == 7 - 11


def test_position_ids_rejects_mismatched_runs() -> None:
    proc = _processor()
    with pytest.raises(ValueError):
        proc.position_ids(np.array([IMAGE_ID] * 5), [_item("image", (1, 4, 6))])
    with pytest.raises(ValueError):
        proc.position_ids(np.array([IMAGE_ID] * 6), [])
    with pytest.raises(ValueError):
        proc.position_ids(np.array([VIDEO_ID] * 6), [_item("image", (1, 4, 6))])


def test_decode_positions_shift_rows_by_rope_delta() -> None:
    positions = Qwen4MoeProcessor.decode_position_ids(history=10, count=2, rope_delta=-3)
    assert positions[0].tolist() == [10, 11]
    assert positions[1:].tolist() == [[7, 8]] * 3


def test_video_timestamps_use_merge_sized_groups() -> None:
    proc = _processor()
    item = _item("video", (2, 4, 4), [0, 4, 8, 12], fps=8.0)
    assert proc.video_timestamps(item) == pytest.approx([0.25, 1.25])
    # odd number of indices: the last one repeats; no fps falls back to 24
    assert proc.video_timestamps(_item("video", (2, 4, 4), [0, 24, 48])) == pytest.approx([0.5, 2.0])


def test_expand_prompt_replaces_tags_in_order_and_prepends_untagged_items() -> None:
    proc = _processor()
    image = _item("image", (1, 4, 6))
    video = _item("video", (2, 4, 4), [0, 1, 2, 3], fps=2.0)
    expanded = proc.expand_prompt(f"a{VIDEO_TAG}b", [image], [video])
    image_run = VISION_START + IMAGE_PAD * 6 + VISION_END
    video_runs = "".join(f"<{ts} seconds>" + VISION_START + VIDEO_PAD * 4 + VISION_END for ts in ("0.2", "1.2"))
    assert expanded == image_run + "a" + video_runs + "b"


def test_expand_prompt_rejects_more_tags_than_inputs() -> None:
    with pytest.raises(ValueError):
        _processor().expand_prompt(IMAGE_TAG * 2, [_item("image", (1, 4, 4))], [])


def test_vision_inputs_identity_grid_hits_table_rows_exactly() -> None:
    proc = _processor(side=4)
    side = proc.vision_inputs([(1, 4, 4)])
    weights, indices = side["pos_weights"], side["pos_indices"]
    assert weights.shape == indices.shape == (4, 16)
    assert np.allclose(weights.sum(axis=0), 1.0)
    # same size as the table: every patch takes its own row with weight 1 (tap 0)
    assert np.allclose(weights[0], 1.0)
    # patches are in spatial-merge order: 2x2 blocks, row-major within and across blocks
    rows = [0, 0, 1, 1, 0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 3, 3]
    cols = [0, 1, 0, 1, 2, 3, 2, 3, 0, 1, 0, 1, 2, 3, 2, 3]
    assert indices[0].tolist() == [r * 4 + c for r, c in zip(rows, cols)]
    assert side["rotary_pos_emb"].shape == (16, 8)
    assert np.allclose(side["rotary_pos_emb"][:, 0], rows)
    assert np.allclose(side["rotary_pos_emb"][:, 4], cols)


def test_vision_inputs_interpolates_and_masks_per_frame() -> None:
    proc = _processor(side=8)
    side = proc.vision_inputs([(2, 4, 4), (1, 2, 6)])
    weights, indices = side["pos_weights"], side["pos_indices"]
    assert weights.shape == (4, 44)
    assert np.allclose(weights.sum(axis=0), 1.0)
    assert indices.min() >= 0 and indices.max() < 64
    mask = side["attention_mask"][0]
    assert mask.shape == (44, 44)
    for begin, size in ((0, 16), (16, 16), (32, 12)):
        assert (mask[begin : begin + size, begin : begin + size] == 0).all()
    assert np.isneginf(mask[0, 16]) and np.isneginf(mask[20, 40])
    assert proc.vision_inputs([(2, 4, 4), (1, 2, 6)]) is side  # cached


# ------------------------------------------------------------------------------------------------ sampler
def test_greedy_sampler_takes_argmax_and_applies_repetition_penalty() -> None:
    logits = np.array([1.0, 3.0, 2.5, -1.0], np.float32)
    assert Sampler(GenerationConfig(), [], 4).sample(logits) == 1
    # token 1 was in the prompt: 3.0 / 2 = 1.5 < 2.5
    assert Sampler(GenerationConfig(repetition_penalty=2.0), [1], 4).sample(logits) == 2


def test_sampler_presence_penalty_applies_to_generated_tokens() -> None:
    sampler = Sampler(GenerationConfig(presence_penalty=1.0), [], 3)
    logits = np.array([2.0, 1.5, 0.0], np.float32)
    assert sampler.sample(logits) == 0
    assert sampler.sample(logits) == 1  # 2.0 - 1.0 < 1.5


def test_sampler_min_new_tokens_blocks_stop_ids() -> None:
    config = GenerationConfig(stop_token_ids={0}, min_new_tokens=1)
    sampler = Sampler(config, [], 3)
    logits = np.array([5.0, 1.0, 0.0], np.float32)
    assert sampler.sample(logits) == 1
    assert sampler.sample(logits) == 0


def test_multinomial_sampler_respects_top_k_and_seed() -> None:
    logits = np.array([0.0, 4.0, 3.9, -2.0], np.float32)
    top1 = Sampler(GenerationConfig(do_sample=True, top_k=1), [], 4)
    assert all(top1.sample(logits) == 1 for _ in range(20))
    draws = [Sampler(GenerationConfig(do_sample=True, top_k=2, rng_seed=7), [], 4).sample(logits) for _ in range(5)]
    assert len(set(draws)) == 1 and draws[0] in (1, 2)
    tiny_top_p = Sampler(GenerationConfig(do_sample=True, top_p=0.01), [], 4)
    assert all(tiny_top_p.sample(logits) == 1 for _ in range(20))


def test_streamer_stop_statuses() -> None:
    assert _streamer_stops(None) is False
    assert _streamer_stops(True) is True
    assert _streamer_stops(SimpleNamespace(name="RUNNING")) is False
    assert _streamer_stops(SimpleNamespace(name="CANCEL")) is True


def test_generation_config_reads_eos_list(tmp_path) -> None:
    (tmp_path / "generation_config.json").write_text(
        json.dumps({"do_sample": True, "temperature": 0.6, "top_k": 20, "eos_token_id": [5, 6]})
    )
    config = GenerationConfig.from_model_dir(tmp_path)
    assert config.do_sample and config.temperature == 0.6 and config.top_k == 20
    assert config.stop_token_ids == {5, 6}
    assert GenerationConfig.from_model_dir(tmp_path / "missing").stop_token_ids == set()


# ------------------------------------------------------------------------------------------------ engine
def test_is_qwen4_moe_checkpoint(tmp_path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    assert not is_qwen4_moe_checkpoint(str(tmp_path))  # no weights
    (tmp_path / "model.safetensors").write_bytes(b"")
    assert is_qwen4_moe_checkpoint(str(tmp_path))
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen3_vl"}))
    assert not is_qwen4_moe_checkpoint(str(tmp_path))


def test_collect_vision_places_tags_and_decodes_media() -> None:
    engine = _engine()
    messages = [
        {"role": "system", "content": "sys"},
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "look "},
                {"type": "image_url", "image_url": {"url": _png_data_url()}},
                {"type": "video", "video": [_png_data_url(), _png_data_url((0, 255, 0))], "fps": 2},
            ],
        },
    ]
    text_messages, raw = engine._collect_vision(messages)
    assert text_messages[1]["content"] == "look " + IMAGE_TAG + VIDEO_TAG
    assert len(raw.images) == 1 and raw.images[0].size == (8, 6)
    assert raw.videos[0].shape == (2, 6, 8, 3) and raw.video_fps == [2.0]


@pytest.mark.parametrize(
    "item",
    [
        {"type": "image_url", "image_url": {"url": "https://example.com/cat.png"}},
        {"type": "video", "video": []},
        {"type": "video", "video": [_png_data_url()], "fps": 0},
    ],
)
def test_bad_vision_items_are_request_errors(item) -> None:
    engine = _engine()
    with pytest.raises(VisionInputError):
        engine.prepare_inputs([{"role": "user", "content": [item]}])


def test_undecodable_image_is_a_request_error() -> None:
    engine = _engine()
    bad = "data:image/png;base64," + base64.b64encode(b"not an image").decode()
    with pytest.raises(VisionInputError):
        engine.prepare_inputs([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": bad}}]}])


def test_prepare_inputs_preprocesses_in_python() -> None:
    engine = _engine()
    request = engine.prepare_inputs(
        [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": _png_data_url()}}, {"type": "text", "text": "hi"}]}]
    )
    assert request.prompt == f"<user>{IMAGE_TAG}hi<assistant>"
    assert len(request.images) == 1 and request.videos == []
    assert request.preprocess_ms >= 0


def test_stray_tags_are_stripped_without_inputs_and_rejected_with_too_few() -> None:
    engine = _engine()
    request = engine._strip_stray_vision_tokens(PreparedRequest(f"quote {IMAGE_TAG} it"))
    assert IMAGE_TAG not in request.prompt
    with pytest.raises(VisionInputError):
        engine._strip_stray_vision_tokens(PreparedRequest(IMAGE_TAG * 2, images=[_item("image", (1, 4, 4))]))


def test_create_generation_config_maps_request_fields() -> None:
    engine = _engine()
    config = OVGenAI_GenConfig(
        messages=[{"role": "user", "content": "x"}],
        max_tokens=12,
        temperature=0.7,
        top_k=5,
        top_p=0.9,
        repetition_penalty=1.1,
        presence_penalty=0.5,
        seed=3,
    )
    generation = engine.create_generation_config(config)
    assert generation.max_new_tokens == 12 and generation.do_sample and generation.temperature == 0.7
    assert (generation.top_k, generation.top_p, generation.repetition_penalty) == (5, 0.9, 1.1)
    assert generation.presence_penalty == 0.5 and generation.frequency_penalty == 0.0
    assert generation.rng_seed == 3 and generation.stop_token_ids == {0}
    greedy = engine.create_generation_config(OVGenAI_GenConfig(messages=[{"role": "user", "content": "x"}], temperature=0.0))
    assert not greedy.do_sample


def test_generate_text_yields_metrics_then_text() -> None:
    engine = _engine()
    config = OVGenAI_GenConfig(messages=[{"role": "user", "content": "hi"}], stream=False)

    async def _run():
        return [item async for item in engine.generate_type(config)]

    metrics, text = asyncio.run(_run())
    assert text == "hello"
    assert metrics["new_token"] == 5 and metrics["input_token"] == 10
    assert metrics["tpot (ms)"] == 5.0 and metrics["stream"] is False
    for key in ("ttft (s)", "prefill_throughput (tokens/s)", "decode_throughput (tokens/s)", "preprocess (s)", "vision_encode (s)"):
        assert key in metrics
    assert engine.pipeline.calls[0].prompt == "<user>hi<assistant>"


def test_generate_stream_yields_chunks_then_metrics() -> None:
    engine = _engine()
    config = OVGenAI_GenConfig(messages=[{"role": "user", "content": "hi"}], stream=True)

    async def _run():
        return [item async for item in engine.generate_type(config)]

    items = asyncio.run(_run())
    assert "".join(items[:-1]) == "hello"
    assert items[-1]["stream"] is True and items[-1]["new_token"] == 5


def test_generate_stream_with_qwen35_tools_streams_deltas() -> None:
    engine = _engine()
    config = OVGenAI_GenConfig(
        messages=[{"role": "user", "content": "hi"}],
        stream=True,
        tools=[{"type": "function", "function": {"name": "f", "parameters": {"type": "object", "properties": {}}}}],
        tool_call_parser="qwen35",
    )
    streamer = engine._select_streamer(config)
    assert type(streamer).__name__ == "Qwen35ToolCallStreamer"

    async def _run():
        return [item async for item in engine.generate_type(config)]

    items = asyncio.run(_run())
    assert isinstance(items[-1], dict) and "ttft (s)" in items[-1]


def test_cancel_stops_the_active_request() -> None:
    engine = _engine(FakePipeline(text="abcdefgh"))
    config = OVGenAI_GenConfig(messages=[{"role": "user", "content": "hi"}], stream=True, request_id="r1")

    async def _run():
        received = []
        async for item in engine.generate_type(config):
            received.append(item)
            if len(received) == 1:
                assert await engine.cancel("r1") is True
        return received

    assert asyncio.run(engine.cancel("other")) is False
    items = asyncio.run(_run())
    assert isinstance(items[-1], dict)


def test_text_streamer_holds_back_incomplete_utf8() -> None:
    class Bytes:
        def decode(self, ids, skip_special_tokens=True):
            return bytes(ids).decode("utf-8", errors="replace")

    async def _run():
        streamer = TextStreamer(Bytes())
        for byte in "é!".encode():
            assert streamer.write(byte) is False
        streamer.end()
        out = []
        while True:
            item = await streamer.text_queue.get()
            if item is None:
                return out
            out.append(item)

    assert asyncio.run(_run()) == ["é", "!"]


def test_tokenizer_adapter_encode_shape() -> None:
    adapter = TokenizerAdapter(FakeTokenizer())
    assert adapter.encode("ab").input_ids.data.tolist() == [[97, 98]]
    assert adapter.decode([104, 105]) == "hi"


def test_load_model_maps_runtime_and_scheduler_config(monkeypatch, tmp_path) -> None:
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    (tmp_path / "model.safetensors").write_bytes(b"")
    captured = {}

    def fake_pipeline(model_path, device, properties, **kwargs):
        captured.update(model_path=model_path, device=device, properties=properties, kwargs=kwargs)
        return FakePipeline()

    monkeypatch.setattr(engine_module, "Qwen4MoePipeline", fake_pipeline)
    config = ModelLoadConfig(
        model_path=str(tmp_path),
        model_name="q4",
        model_type=ModelType.VLM,
        engine=EngineType.OPENVINO,
        device="GPU",
        runtime_config={"PERFORMANCE_HINT": "LATENCY", "WEIGHT_FORMAT": "int4", "WEIGHT_GROUP_SIZE": "64", "WEIGHT_SYM": "true"},
        cache_dir=str(tmp_path / "cache"),
        scheduler_config=SchedulerConfigSchema(max_num_batched_tokens=256, enable_prefix_caching=False, num_kv_blocks=10),
    )
    engine = OV_Qwen4MoeVLM(config)
    engine.load_model(config)
    assert captured["device"] == "GPU"
    assert captured["properties"] == {"PERFORMANCE_HINT": "LATENCY", "CACHE_DIR": str(tmp_path / "cache")}
    kwargs = captured["kwargs"]
    assert kwargs["weight_format"] == "int4" and kwargs["group_size"] == 64 and kwargs["sym"] is True
    assert kwargs["max_num_batched_tokens"] == 256 and kwargs["enable_prefix_caching"] is False
    assert engine.pipeline.lm.max_cache_tokens == 10 * 32


def test_load_model_rejects_exported_ir(tmp_path) -> None:
    config = ModelLoadConfig(
        model_path=str(tmp_path), model_name="q4", model_type=ModelType.VLM, engine=EngineType.OPENVINO, device="CPU"
    )
    with pytest.raises(ValueError):
        OV_Qwen4MoeVLM(config).load_model(config)


def test_unload_releases_pipeline() -> None:
    engine = _engine()
    pipeline = engine.pipeline

    class Registry:
        async def register_unload(self, name):
            return True

    assert asyncio.run(engine.unload_model(Registry(), "q4")) is True
    assert pipeline.released and engine.pipeline is None


# ------------------------------------------------------------------------------------------------ server wiring
def test_ovgenai_vlm_load_of_a_qwen4_moe_checkpoint_routes_to_openvino_engine(monkeypatch, tmp_path) -> None:
    import src.server.model_registry as registry_module

    (tmp_path / "config.json").write_text(json.dumps({"model_type": "qwen4_moe"}))
    (tmp_path / "model.safetensors").write_bytes(b"")
    loaded = []
    monkeypatch.setattr(OV_Qwen4MoeVLM, "load_model", lambda self, loader: loaded.append(loader.model_path))
    config = ModelLoadConfig(
        model_path=str(tmp_path), model_name="q4", model_type=ModelType.VLM, engine=EngineType.OV_GENAI, device="CPU"
    )
    instance = asyncio.run(registry_module.create_model_instance(config))
    assert isinstance(instance, OV_Qwen4MoeVLM) and loaded == [str(tmp_path)]
    assert registry_module.MODEL_CLASS_REGISTRY[(EngineType.OPENVINO, ModelType.VLM)].endswith("OV_Qwen4MoeVLM")


def test_worker_turns_vision_errors_into_request_errors() -> None:
    from src.server.worker_registry import InferWorker, WorkerPacket

    class Rejecting:
        def generate_type(self, gen_config):
            async def _gen():
                raise VisionInputError("bad image")
                yield  # pragma: no cover

            return _gen()

    packet = WorkerPacket(
        request_id="r", id_model="q4", gen_config=OVGenAI_GenConfig(messages=[{"role": "user", "content": "x"}], stream=False)
    )
    result = asyncio.run(InferWorker.infer_vlm(packet, Rejecting()))
    assert isinstance(result.request_error, VisionInputError)


# ------------------------------------------------------------------------------------------------ end to end
MODEL_DIR = os.getenv("OPENARC_QWEN4_MOE_TEST_MODEL")


@pytest.mark.skipif(not MODEL_DIR, reason="set OPENARC_QWEN4_MOE_TEST_MODEL to a qwen4_moe Hugging Face checkpoint")
def test_end_to_end_generation_on_cpu(tmp_path) -> None:
    config = ModelLoadConfig(
        model_path=MODEL_DIR,
        model_name="q4",
        model_type=ModelType.VLM,
        engine=EngineType.OPENVINO,
        device="CPU",
        cache_dir=str(tmp_path),
    )
    engine = OV_Qwen4MoeVLM(config)
    engine.load_model(config)
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": _png_data_url(size=(64, 48))}},
                {"type": "text", "text": "Describe the image."},
            ],
        }
    ]

    async def _run(stream, **kwargs):
        gen = OVGenAI_GenConfig(**{"max_tokens": 8, "temperature": 0.0, "stream": stream, **kwargs})
        return [item async for item in engine.generate_type(gen)]

    metrics, text = asyncio.run(_run(False, messages=messages))
    streamed = asyncio.run(_run(True, messages=messages))
    assert metrics["new_token"] >= 1 and isinstance(text, str)
    # the linear-attention state is reset between requests: the same request gives the same text, streamed or not
    assert "".join(streamed[:-1]) == text
    assert streamed[-1]["prefix_cache_hit_tokens"] == 0

    # A prompt that extends the cached one reuses it (KV blocks and linear-attention state) and decodes the same
    # tokens as a run from scratch.
    prompt = engine.tokenizer.apply_chat_template(
        [{"role": "user", "content": "Say something."}], tokenize=False, add_generation_prompt=True
    )
    asyncio.run(_run(False, prompt=prompt, max_tokens=1))
    reused_metrics, reused_text = asyncio.run(_run(False, prompt=prompt + "<|im_end|>"))
    engine.pipeline.reset_cache()
    fresh_metrics, fresh_text = asyncio.run(_run(False, prompt=prompt + "<|im_end|>"))
    assert reused_metrics["prefix_cache_hit_tokens"] == reused_metrics["input_token"] - 1
    assert fresh_metrics["prefix_cache_hit_tokens"] == 0
    assert reused_text == fresh_text
