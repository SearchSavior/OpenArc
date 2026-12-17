"""Model-independent pieces of the genai-free VLM runtime: sampler, prepared prompts, the embedder's job / token-input
bookkeeping, IR input fitting, registries, streaming fallback."""

import importlib
import json
import sys

import numpy as np
import pytest

from src.engine.openvino.vlm.architecture import Architecture, LMInput, UnsupportedModelError
from src.engine.openvino.vlm.embedder import SOURCES, PromptEmbedder
from src.engine.openvino.vlm.encoders import ENCODERS, Encoder, EncoderOutput
from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.postprocess.parser import OutputParser
from src.engine.openvino.vlm.preprocess.base import Preprocessor
from src.engine.openvino.vlm.preprocess.prepared import PreparedPrompt, VisionJob
from src.engine.openvino.vlm.sampler import GenerationConfig, Sampler


# ------------------------------------------------------------------------------------------------ sampler
def _logits(*values):
    return np.asarray(values, dtype=np.float32)


def test_greedy_and_suppression():
    sampler = Sampler(GenerationConfig(), prompt_ids=[0], suppressed_token_ids=[2])
    assert sampler.sample(_logits(0.1, 0.5, 9.0, 0.2)) == 1


def test_min_new_tokens_blocks_stop_ids():
    config = GenerationConfig(min_new_tokens=2, stop_token_ids={3})
    sampler = Sampler(config, prompt_ids=[0])
    logits = _logits(0.0, 1.0, 0.0, 5.0)
    assert sampler.sample(logits) == 1
    assert sampler.sample(logits) == 1
    assert sampler.sample(logits) == 3
    assert sampler.is_stop(3)
    assert not Sampler(GenerationConfig(stop_token_ids={3}, ignore_eos=True), [0]).is_stop(3)


def test_repetition_penalty_matches_hf():
    torch = pytest.importorskip("torch")
    from transformers.generation.logits_process import RepetitionPenaltyLogitsProcessor

    rng = np.random.default_rng(0)
    logits = rng.standard_normal(32).astype(np.float32)
    prompt = [1, 4, 4, 9]
    sampler = Sampler(GenerationConfig(repetition_penalty=1.3), prompt)
    sampler.counts = {17: 1}
    ours = sampler.process(logits)
    ref = RepetitionPenaltyLogitsProcessor(1.3)(torch.tensor([prompt + [17]]), torch.tensor(logits)[None])[0].numpy()
    np.testing.assert_allclose(ours, ref, rtol=1e-6)


def test_presence_and_frequency_penalties_apply_to_generated_tokens_only():
    sampler = Sampler(GenerationConfig(presence_penalty=0.5, frequency_penalty=0.25), prompt_ids=[0])
    sampler.counts = {1: 2, 2: 1}
    out = sampler.process(_logits(1.0, 1.0, -1.0, 1.0))
    # token 0 is only in the prompt: untouched; positive logits move down, negative ones further down.
    np.testing.assert_allclose(out, [1.0, 1.0 - 0.5 - 0.5, -1.0 + 0.5 + 0.25, 1.0])


def test_top_k_top_p_restrict_candidates():
    probs = np.log(np.asarray([0.5, 0.3, 0.15, 0.05], dtype=np.float32))
    seen = set()
    sampler = Sampler(GenerationConfig(do_sample=True, top_p=0.7, rng_seed=0), prompt_ids=[0])
    for _ in range(300):
        seen.add(sampler.sample(probs))
    assert seen == {0, 1}
    seen = set()
    sampler = Sampler(GenerationConfig(do_sample=True, top_k=1, rng_seed=0), prompt_ids=[0])
    for _ in range(50):
        seen.add(sampler.sample(probs))
    assert seen == {0}


def test_seeded_sampling_is_reproducible():
    logits = np.random.default_rng(1).standard_normal(64).astype(np.float32)

    def draw(seed):
        sampler = Sampler(GenerationConfig(do_sample=True, temperature=1.5, rng_seed=seed), prompt_ids=[0])
        return [sampler.sample(logits) for _ in range(20)]

    assert draw(7) == draw(7)
    assert draw(7) != draw(8)


def test_generation_config_from_model_dir(tmp_path):
    (tmp_path / "generation_config.json").write_text(json.dumps({"eos_token_id": [5, 6], "do_sample": True, "top_k": 20, "temperature": 0.7}))
    config = GenerationConfig.from_model_dir(tmp_path, max_new_tokens=8, top_k=None)
    assert config.stop_token_ids == {5, 6}
    assert config.do_sample and config.top_k == 20 and config.temperature == pytest.approx(0.7)
    assert config.max_new_tokens == 8
    with pytest.raises(TypeError):
        GenerationConfig.from_model_dir(tmp_path, not_an_option=1)


# ------------------------------------------------------------------------------------------------ prepared prompt
def test_prepared_prompt_validation():
    assert PreparedPrompt([[1, 2, 3]]).input_ids.tolist() == [1, 2, 3]
    with pytest.raises(ValueError):
        PreparedPrompt([[1, 2], [3, 4]])
    with pytest.raises(ValueError):
        PreparedPrompt([])
    with pytest.raises(ValueError, match="cover"):
        PreparedPrompt([1, 2, 3], position_ids=np.arange(2))
    with pytest.raises(VisionInputError, match="outside"):
        PreparedPrompt([1, 2, 3], jobs=[VisionJob({}, [2, 3])])
    with pytest.raises(VisionInputError, match="same prompt position"):
        PreparedPrompt([1, 2, 3], jobs=[VisionJob({}, [0, 1]), VisionJob({}, [1])])
    prepared = PreparedPrompt([5, 6, 7, 8], jobs=[VisionJob({}, [1, 2])], embedding_ids=[5, 0, 0, 8])
    assert prepared.vision_mask.tolist() == [False, True, True, False]
    assert prepared.lookup_ids.tolist() == [5, 0, 0, 8]


def test_decode_positions_continue_each_row_with_its_offset():
    flat = PreparedPrompt([1, 2, 3], position_offsets=4)
    assert flat.decode_positions(3, 2).tolist() == [7, 8]
    rows = PreparedPrompt([1, 2, 3], position_ids=np.zeros((4, 3)), position_offsets=[0, 5, 5, 5])
    np.testing.assert_array_equal(rows.decode_positions(3, 1), [[3], [8], [8], [8]])
    np.testing.assert_array_equal(PreparedPrompt([1, 2], position_ids=np.zeros((3, 2))).decode_positions(2, 1), [[2], [2], [2]])


# ------------------------------------------------------------------------------------------------ embedder
H = 3


class _TextEmbeddings:
    def first_output(self, input):
        ids = np.asarray(input).reshape(-1)
        return np.repeat(ids[:, None].astype(np.float32), H, axis=1)[None]


class _Encoder(Encoder):
    """Rows -(value), deepstack rows +(value) on 2 layers, for a job whose ``inputs["value"]`` is ``value``; ``extra``
    rows of padding after them (like Gemma 4 Unified's encoder)."""

    def __init__(self, deepstack=True, extra=0):
        self.deepstack_layers = 2 if deepstack else 0
        self.extra = extra

    def run(self, job):
        rows = len(job.targets) + self.extra
        value = float(job.inputs["value"])
        features = np.full((rows, H), -value, np.float32)
        features[len(job.targets) :] = 99
        return EncoderOutput(features, np.full((2, rows, H), value, np.float32) if self.deepstack_layers else None)


def _embedder(lm_inputs, deepstack=True, extra=0):
    """A ``PromptEmbedder`` with host stubs for its IRs, and the sources of ``lm_inputs``."""
    embedder = object.__new__(PromptEmbedder)
    embedder.text_embeddings = _TextEmbeddings()
    embedder.hidden_size = H
    embedder.encoder = _Encoder(deepstack, extra)
    embedder.inputs = frozenset(LMInput(i) for i in lm_inputs)
    embedder.sources = [cls(embedder) for cls in dict.fromkeys(SOURCES[i] for i in sorted(embedder.inputs))]
    return embedder


QWEN3_VL_INPUTS = {"deepstack_visual_embeds", "visual_pos_masks"}


def test_embedder_writes_job_rows_and_orders_deepstack_by_position():
    prepared = PreparedPrompt(
        [10, 11, 12, 13, 14, 15],
        jobs=[VisionJob({"value": 2}, [4, 5]), VisionJob({"value": 1}, [1, 2])],
        embedding_ids=[10, 0, 0, 13, 0, 0],
    )
    prompt = _embedder(QWEN3_VL_INPUTS).embed(prepared)
    np.testing.assert_array_equal(prompt.inputs_embeds[:, 0], [10, -1, -1, 13, -2, -2])
    (state,) = prompt.sources.values()
    assert state.mask.tolist() == [False, True, True, False, True, True]
    np.testing.assert_array_equal(state.rows[0, :, 0], [1, 1, 2, 2])


def test_step_slices_every_source():
    T = 6
    prepared = PreparedPrompt(
        np.arange(T),
        position_ids=np.arange(3 * T).reshape(3, T),
        jobs=[VisionJob({"value": 1}, [1, 2]), VisionJob({"value": 2}, [4])],
    )
    prompt = _embedder(QWEN3_VL_INPUTS).embed(prepared)
    step = prompt.step(2, 5)
    assert set(step.inputs) == {"position_ids", *QWEN3_VL_INPUTS}
    np.testing.assert_array_equal(step.inputs_embeds, prompt.inputs_embeds[2:5])
    np.testing.assert_array_equal(step.inputs["position_ids"], prepared.position_ids[:, 2:5])
    np.testing.assert_array_equal(step.inputs["visual_pos_masks"], [[True, False, True]])
    # Vision tokens 2 and 4 of the prompt are the 2nd and 3rd deepstack rows.
    np.testing.assert_array_equal(step.inputs["deepstack_visual_embeds"][0, :, 0], [1, 2])
    empty = prompt.step(5, 6)
    assert empty.inputs["deepstack_visual_embeds"].shape == (2, 1, H)
    assert not empty.inputs["deepstack_visual_embeds"].any() and not empty.inputs["visual_pos_masks"].any()


def test_job_rows_drop_the_encoders_padding():
    """A job's ``rows`` keep the encoder rows that go to its targets; padding rows never reach the prompt."""
    embedder = _embedder(set(), extra=3)
    with pytest.raises(VisionInputError, match="5 rows for 2"):
        embedder.embed(PreparedPrompt([1, 2, 3], jobs=[VisionJob({"value": 1}, [0, 1])]))
    prompt = embedder.embed(PreparedPrompt([1, 2, 3], jobs=[VisionJob({"value": 1}, [0, 1], rows=[0, 1])]))
    np.testing.assert_array_equal(prompt.inputs_embeds[:, 0], [-1, -1, 3])
    with pytest.raises(VisionInputError, match="keeps row 7 of 5"):
        embedder.embed(PreparedPrompt([1, 2, 3], jobs=[VisionJob({"value": 1}, [0, 1], rows=[0, 7])]))
    with pytest.raises(VisionInputError, match="keeps 1 rows for 2 targets"):
        VisionJob({}, [0, 1], rows=[0])


def test_deepstack_needs_an_encoder_that_emits_it():
    with pytest.raises(ValueError, match="deepstack"):
        _embedder(QWEN3_VL_INPUTS, deepstack=False)
    text_only = _embedder(QWEN3_VL_INPUTS).embed(PreparedPrompt([1, 2]))
    (state,) = text_only.sources.values()
    assert state.rows.shape == (2, 0, H) and not state.mask.any()


def test_token_types_are_one_for_every_media_token():
    """The paged kernel attends bidirectionally within runs of exactly 1: video (2) goes in as 1 too."""
    types = np.array([0, 1, 1, 0, 2, 2, 2, 0])[:, None]
    prompt = _embedder({"token_type_ids"}).embed(PreparedPrompt(np.arange(8), token_inputs={"token_type_ids": types}))
    np.testing.assert_array_equal(prompt.step(0, 8).inputs["token_type_ids"][:, 0], [0, 1, 1, 0, 1, 1, 1, 0])
    assert prompt.spans() == [(1, 3), (4, 7)]
    with pytest.raises(VisionInputError, match="token_type_ids"):
        _embedder({"token_type_ids"}).embed(PreparedPrompt([1, 2]))


@pytest.mark.parametrize(
    "start,size,end",
    [
        (0, 2, 1),  # a cut inside a run ends the step before it when the step holds something before it
        (0, 1, 1),
        (1, 1, 3),  # a step that starts on a run holds it whole, whatever the size
        (3, 2, 4),
        (4, 1, 7),
        (0, 4, 4),  # a cut on a run edge stays
        (3, 100, 8),
    ],
)
def test_chunk_end_keeps_runs_whole(start, size, end):
    types = np.array([0, 1, 1, 0, 2, 2, 2, 0])[:, None]
    prompt = _embedder({"token_type_ids"}).embed(PreparedPrompt(np.arange(8), token_inputs={"token_type_ids": types}))
    assert prompt.chunk_end(start, size) == end


def test_decode_step_gives_text_inputs_and_continued_positions():
    embedder = _embedder({*QWEN3_VL_INPUTS, "token_type_ids"})
    prepared = PreparedPrompt([1, 2, 3], position_ids=np.zeros((3, 3)), position_offsets=7, token_inputs={"token_type_ids": np.ones((3, 1), np.int64)})
    prompt = embedder.embed(prepared)
    step = embedder.decode_step(prompt, [42], past_len=3)
    np.testing.assert_array_equal(step.inputs_embeds, [[42, 42, 42]])
    np.testing.assert_array_equal(step.inputs["position_ids"], [[10], [10], [10]])
    assert step.inputs["token_type_ids"].tolist() == [[0]]
    assert step.inputs["visual_pos_masks"].tolist() == [[False]]
    assert step.inputs["deepstack_visual_embeds"].shape == (2, 1, H)


def test_ir_inputs_are_fitted_to_the_port_rank(tmp_path):
    ov = pytest.importorskip("openvino")
    from openvino import opset13 as ops

    from src.engine.openvino.vlm.ir import IRModel

    x = ops.parameter([1, -1], np.int64, name="position_ids")
    model = ov.Model([ops.multiply(x, ops.constant(np.int64(2)))], [x], "double")
    ov.save_model(model, tmp_path / "openvino_double_model.xml")
    ir = IRModel(ov.Core(), tmp_path / "openvino_double_model.xml", "CPU", {})
    np.testing.assert_array_equal(ir.first_output(position_ids=np.array([1, 2, 3], dtype=np.int32)), [[2, 4, 6]])
    np.testing.assert_array_equal(ir.first_output(position_ids=np.array([[[4]]])), [[8]])
    with pytest.raises(ValueError, match="needs inputs"):
        ir()


# ------------------------------------------------------------------------------------------------ architectures
def test_every_architecture_is_fully_described():
    """Each description names classes the runtime has: a preprocessor of its own, an encoder for its vision
    dataflow, an output parser, a source for every language-model input it may take."""
    for architecture in Architecture:
        description = architecture.description
        assert issubclass(description.preprocessor, Preprocessor), architecture.name
        assert issubclass(description.parser, OutputParser), architecture.name
        assert description.vision in ENCODERS, architecture.name
        assert set(description.lm_inputs.required | description.lm_inputs.optional) <= set(SOURCES), architecture.name
        assert Architecture.named(architecture.name) is architecture
    with pytest.raises(UnsupportedModelError, match="LlavaForConditionalGeneration is not a supported architecture"):
        Architecture.named("LlavaForConditionalGeneration")


# ------------------------------------------------------------------------------------------------ streaming
def test_streaming_fallback_without_genai(monkeypatch):
    import src.engine.streaming as streaming

    monkeypatch.setitem(sys.modules, "openvino_genai", None)
    fallback = importlib.reload(streaming)
    try:
        assert not fallback.HAVE_GENAI
        assert [s.name for s in fallback.StreamingStatus] == ["RUNNING", "STOP", "CANCEL", "TOOL_CALL_STOP"]
        parser = fallback.IncrementalParser()
        assert parser.get_status() == fallback.StreamingStatus.RUNNING
        parser.set_status(fallback.StreamingStatus.TOOL_CALL_STOP)
        assert parser.get_status() == fallback.StreamingStatus.TOOL_CALL_STOP
        parser.reset()
        assert parser.get_status() == fallback.StreamingStatus.RUNNING
        assert fallback.keeps_running(fallback.StreamingStatus.RUNNING)
        assert not fallback.keeps_running(fallback.StreamingStatus.CANCEL)
        assert fallback.keeps_running(None) and not fallback.keeps_running(True)
    finally:
        monkeypatch.undo()
        importlib.reload(streaming)
