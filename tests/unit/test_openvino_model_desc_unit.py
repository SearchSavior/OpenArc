"""The openvino engine's model definitions (``model_desc.ArcModelDesc``), on hand-built signatures and configs.

A model is selected by its registered ``model_type`` (``ArcModelType``); its ``config.json`` and graphs are then
checked against that one definition. ``tests/tiny_vlm/test_tiny_vlm.py`` runs the checks on real exports; here:

* every ``model_type`` selects exactly one definition, and the server's ``ModelType`` offers each;
* ``check_config`` refuses a ``config.json`` that names another model;
* every definition admits its own graph signature, with and without its optional parts; the graphs alone tell
  every two definitions apart except those that differ only in what ``config.json`` says;
* exports OpenArc does not run (earlier MiniCPM releases, a plain LLaVA) are refused, saying what differs.
"""

from __future__ import annotations

import itertools

import pytest

from src.engine.openvino.model_desc import (
    COMMON_LM_INPUTS,
    STATE_CACHES,
    ArcModelDesc,
    ArcModelType,
    LMInput,
    Parts,
    Signature,
    State,
    UnsupportedModelError,
    matching,
    parts,
    state_kind,
)
from src.engine.openvino.model_type import VISION_LANGUAGE, is_arc_model_type

MODELS = list(ArcModelDesc)


def _signature(model: ArcModelDesc, optional: bool = False, **changes) -> Signature:
    """The signature an export of ``model`` has (with every optional part when ``optional``)."""

    def pick(spec: Parts):
        return frozenset(spec.required | (spec.optional if optional else frozenset()))

    fields = dict(
        irs=pick(model.irs),
        lm_inputs=pick(model.lm_inputs),
        states=pick(model.states),
        vision_inputs=pick(model.vision_inputs),
        router=bool(model.router),
        position_rows=model.position_rows if model.stateful_positions else None,
    )
    fields.update(changes)
    return Signature(**fields)


def _config(model: ArcModelDesc, **changes) -> dict:
    return {"model_type": model.model_type.value, "architectures": [model.name], **changes}


# ================================================================================================ model types
def test_every_model_type_selects_one_definition():
    assert sorted(m.model_type for m in MODELS) == sorted(ArcModelType)
    for model_type in ArcModelType:
        model = ArcModelDesc.of(model_type)
        assert model.model_type is model_type
        assert ArcModelDesc.of(model_type.value) is model


def test_the_server_registers_every_model_type():
    from src.server.schemas.registration import ModelType, is_vision_language

    for model_type in ArcModelType:
        registered = ModelType(model_type.value)
        assert ArcModelDesc.of(registered).model_type is model_type
        assert is_arc_model_type(registered) and is_vision_language(registered) == (model_type.value in VISION_LANGUAGE)
    assert not is_arc_model_type(ModelType.VLM) and is_vision_language(ModelType.VLM)
    assert not is_arc_model_type(ModelType.LLM) and not is_vision_language(ModelType.LLM)


def test_the_registry_loads_every_model_type_with_the_openvino_engine():
    from src.server.model_registry import MODEL_CLASS_REGISTRY
    from src.server.schemas.registration import EngineType, ModelType

    for model_type in ArcModelType:
        assert MODEL_CLASS_REGISTRY[(EngineType.OPENVINO, ModelType(model_type.value))] == "src.engine.openvino.engine.OV_VLM"
    assert (EngineType.OPENVINO, ModelType.VLM) not in MODEL_CLASS_REGISTRY


@pytest.mark.parametrize("value", ["vlm", "llava", "minicpmv", "minicpmv4_6"])
def test_an_undefined_model_type_is_refused(value):
    with pytest.raises(UnsupportedModelError, match=f"{value!r} is not a model type the openvino engine defines"):
        ArcModelDesc.of(value)


def test_members_are_named_after_the_class_their_checkpoints_declare():
    for model in MODELS:
        assert ArcModelDesc.named(model.name) is model
    assert ArcModelDesc.Qwen4MoeForConditionalGeneration is not ArcModelDesc.Qwen4ExpForConditionalGeneration


# ================================================================================================ config.json
@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name)
def test_the_models_own_config_is_accepted(model):
    model.check_config(_config(model))
    model.check_config(_config(model, architectures=["Other", model.name]))


def test_a_config_of_another_model_is_refused():
    gemma = ArcModelDesc.Gemma4ForConditionalGeneration
    with pytest.raises(UnsupportedModelError, match="model_type is 'gemma4_unified', not 'gemma4'"):
        gemma.check_config(_config(ArcModelDesc.Gemma4UnifiedForConditionalGeneration))
    with pytest.raises(UnsupportedModelError, match=r"architectures are \['Gemma4UnifiedForConditionalGeneration'\]"):
        gemma.check_config(_config(gemma, architectures=["Gemma4UnifiedForConditionalGeneration"]))
    with pytest.raises(UnsupportedModelError, match=r"model_type is None.*architectures are \[\]"):
        gemma.check_config({})


def test_qwen4_moe_and_exp_differ_only_in_their_config():
    """transformers derives Qwen4Moe from Qwen4Exp with other defaults: one graph, two registered models."""
    exp, moe = ArcModelDesc.Qwen4ExpForConditionalGeneration, ArcModelDesc.Qwen4MoeForConditionalGeneration
    assert exp.matches(_signature(moe)) and moe.matches(_signature(exp))
    with pytest.raises(UnsupportedModelError, match="model_type is 'qwen4_exp', not 'qwen4_moe'"):
        moe.check_config(_config(exp))


# ================================================================================================ graphs
@pytest.mark.parametrize("model", MODELS, ids=lambda m: m.name)
@pytest.mark.parametrize("optional", [False, True], ids=["required", "with-optional"])
def test_a_models_export_is_admitted_by_its_definition(model, optional):
    signature = _signature(model, optional)
    assert model.differences(signature) == []
    assert model in matching(signature)


def _overlap(a: Parts, b: Parts) -> bool:
    """Whether one set of names is admitted by both."""
    union = a.required | b.required
    return union <= (a.required | a.optional) and union <= (b.required | b.optional)


def _may_share_a_signature(a: ArcModelDesc, b: ArcModelDesc) -> bool:
    same_parts = all(_overlap(getattr(a, f), getattr(b, f)) for f in ("irs", "lm_inputs", "states", "vision_inputs"))
    same_router = a.router is None or b.router is None or a.router == b.router
    rows = lambda m: m.position_rows if m.stateful_positions else None  # noqa: E731
    return same_parts and same_router and rows(a) == rows(b)


def test_only_config_tells_some_definitions_apart():
    """The graphs tell every two definitions apart (checked exhaustively over the parts, router and position
    layout), except Qwen4-Exp and Qwen4-MoE: for those the registered model_type and config.json decide."""
    shared = {frozenset((a.name, b.name)) for a, b in itertools.combinations(MODELS, 2) if _may_share_a_signature(a, b)}
    assert shared == {frozenset(("Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"))}


def test_the_router_tells_qwen3_5_moe_apart():
    dense, moe = ArcModelDesc.Qwen3_5ForConditionalGeneration, ArcModelDesc.Qwen3_5MoeForConditionalGeneration
    routed = _signature(dense, router=True)
    assert dense.differences(routed) == ["routes to experts"]
    assert matching(routed) == [moe]


def test_a_missing_required_part_is_named():
    gemma = ArcModelDesc.Gemma4ForConditionalGeneration
    assert gemma.differences(_signature(gemma, lm_inputs=frozenset())) == ["language model lacks ['per_layer_inputs']"]


# ================================================================================================ refusals
MINICPM_IRS = frozenset({"language", "text_embeddings", "vision_embeddings"})
HYBRID = frozenset({"key", "value", "conv", "ssm"})
MINICPM_4_7_VISION = frozenset({"pixel_values", "position_ids", "merge_index", "window_index"})
MINICPM_4_7 = ArcModelDesc.MiniCPMV4_7ForConditionalGeneration

REFUSED = {
    # MiniCPM-V 4.6: the 4.7 language model with [batch, T] positions.
    "MiniCPM-V 4.6": (Signature(MINICPM_IRS, frozenset(), HYBRID, MINICPM_4_7_VISION, False, 0), "takes 1-row position_ids, expected 3 row(s)"),
    # MiniCPM-OCR: "4x" downsampling, no window-attention order.
    "MiniCPM-OCR": (
        Signature(MINICPM_IRS, frozenset(), HYBRID, MINICPM_4_7_VISION - {"window_index"}, False, 3),
        "vision encoder lacks ['window_index']",
    ),
    # MiniCPM-V 2.6 / 4.5 / o 2.6: a resampler IR and a plain KV language model.
    "MiniCPM-V 2.6": (
        Signature(MINICPM_IRS | {"resampler"}, frozenset(), frozenset({"key", "value"}), frozenset({"pixel_values", "patch_attention_mask"}), False, 0),
        "IRs has unexpected ['resampler']",
    ),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_earlier_minicpm_exports_are_not_minicpm_v_4_7(name):
    signature, reason = REFUSED[name]
    assert reason in MINICPM_4_7.differences(signature)
    assert matching(signature) == []


def test_an_export_no_model_defines_matches_nothing():
    llava = Signature(MINICPM_IRS, frozenset(), frozenset({"key", "value"}), frozenset({"pixel_values"}), False, 0)
    assert matching(llava) == []


# ================================================================================================ graph vocabulary
@pytest.mark.parametrize(
    "variable,kind",
    [
        ("past_key_values.3.keypresent.3.key", "key"),
        ("past_key_values.0.valuepresent.0.value", "value"),
        ("cache_params.past.conv.0", "conv"),
        ("cache_params.past.ssm.12", "ssm"),
        ("cache_params.past.incomplete_index_key.1", "incomplete_index_key"),
        ("cache_params.past.block_index_key.1", "block_index_key"),
        ("cache_params.past.ple_conv.0", "ple_conv"),
        ("something_else", "something_else"),
    ],
)
def test_state_kind(variable, kind):
    assert state_kind(variable) == kind


def test_every_state_has_a_cache_input():
    assert set(STATE_CACHES) == set(State)
    assert State.KEY.cache == "key_cache" and State.PLE_CONV.cache == State.CONV.cache == "conv_state_table"


def test_parts_admit_required_and_optional_only():
    spec = parts("a", "b", optional=("c",))
    assert spec.admits({"a", "b"}) and spec.admits({"a", "b", "c"})
    assert not spec.admits({"a"}) and not spec.admits({"a", "b", "d"})
    assert spec.differences({"a", "d"}) == ["lacks ['b']", "has unexpected ['d']"]
    assert parts(State.KEY).differences({"key"}) == []  # state kinds compare as their strings


def test_common_inputs_are_not_a_models():
    for model in MODELS:
        names = model.lm_inputs.required | model.lm_inputs.optional
        assert not names & COMMON_LM_INPUTS
        for name in names:
            LMInput(name)  # every one is a known input


def test_the_signature_reads_back():
    text = str(_signature(ArcModelDesc.Lfm3VlForConditionalGeneration))
    assert "no position_ids" in text and "no expert router" in text and "'conv'" in text
