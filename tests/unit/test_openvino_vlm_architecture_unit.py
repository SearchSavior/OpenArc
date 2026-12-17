"""Architecture detection from an export's graph signature (``architecture.py``), on hand-built signatures.

``tests/tiny_vlm/test_tiny_vlm.py::test_export_is_identified_as_its_architecture`` reads the signatures of real
exports; here the descriptions are checked against each other and against exports OpenArc refuses:

* every description admits its own signature, with and without its optional parts;
* no two descriptions admit one signature (checked exhaustively over the parts, router and position layout);
* releases OpenArc does not run (earlier MiniCPM, a plain LLaVA) are refused, naming the closest architecture.
"""

from __future__ import annotations

import itertools

import pytest

from src.engine.openvino.vlm.architecture import (
    COMMON_LM_INPUTS,
    STATE_CACHES,
    Architecture,
    LMInput,
    Parts,
    Signature,
    State,
    UnsupportedModelError,
    identify,
    matching,
    parts,
    state_kind,
)

ARCHITECTURES = list(Architecture)


def _signature(architecture: Architecture, optional: bool = False, **changes) -> Signature:
    """The signature an export of ``architecture`` has (with every optional part when ``optional``)."""
    d = architecture.description

    def pick(spec: Parts):
        return frozenset(spec.required | (spec.optional if optional else frozenset()))

    fields = dict(
        irs=pick(d.irs),
        lm_inputs=pick(d.lm_inputs),
        states=pick(d.states),
        vision_inputs=pick(d.vision_inputs),
        router=bool(d.router),
        position_rows=d.position_rows if d.stateful_positions else None,
    )
    fields.update(changes)
    return Signature(**fields)


# ================================================================================================ helpers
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


def test_common_inputs_are_not_an_architectures():
    for architecture in ARCHITECTURES:
        d = architecture.description
        assert not (d.lm_inputs.required | d.lm_inputs.optional) & COMMON_LM_INPUTS
        for name in d.lm_inputs.required | d.lm_inputs.optional:
            LMInput(name)  # every one is a known input


# ================================================================================================ identification
@pytest.mark.parametrize("architecture", ARCHITECTURES, ids=lambda a: a.name)
@pytest.mark.parametrize("optional", [False, True], ids=["required", "with-optional"])
def test_an_export_is_identified_as_its_architecture(architecture, optional):
    assert identify(_signature(architecture, optional)) is architecture


def _overlap(a: Parts, b: Parts) -> bool:
    """Whether one set of names is admitted by both."""
    union = a.required | b.required
    return union <= (a.required | a.optional) and union <= (b.required | b.optional)


@pytest.mark.parametrize("a,b", list(itertools.combinations(ARCHITECTURES, 2)), ids=lambda x: x.name)
def test_no_signature_matches_two_architectures(a, b):
    """Some part of the signature tells every two descriptions apart, whatever optional parts an export has."""
    da, db = a.description, b.description
    same_parts = all(_overlap(getattr(da, f), getattr(db, f)) for f in ("irs", "lm_inputs", "states", "vision_inputs"))
    same_router = da.router is None or db.router is None or da.router == db.router
    rows = lambda d: d.position_rows if d.stateful_positions else None  # noqa: E731
    assert not (same_parts and same_router and rows(da) == rows(db)), f"{a.name} and {b.name} admit one signature"


def test_qwen4_moe_is_qwen4_exp():
    """transformers derives Qwen4Moe from Qwen4Exp with other defaults: one graph, one architecture."""
    assert Architecture.Qwen4MoeForConditionalGeneration is Architecture.Qwen4ExpForConditionalGeneration
    assert Architecture.named("Qwen4MoeForConditionalGeneration") is Architecture.Qwen4ExpForConditionalGeneration
    assert "Qwen4MoeForConditionalGeneration" in Architecture.__members__


def test_the_router_tells_qwen3_5_moe_apart():
    dense = _signature(Architecture.Qwen3_5ForConditionalGeneration)
    assert identify(Signature(**{**dense.__dict__, "router": True})) is Architecture.Qwen3_5MoeForConditionalGeneration


# ================================================================================================ refusals
MINICPM_IRS = frozenset({"language", "text_embeddings", "vision_embeddings"})
HYBRID = frozenset({"key", "value", "conv", "ssm"})
MINICPM_4_7_VISION = frozenset({"pixel_values", "position_ids", "merge_index", "window_index"})

REFUSED = {
    # MiniCPM-V 4.6: the 4.7 language model with [batch, T] positions.
    "MiniCPM-V 4.6": (Signature(MINICPM_IRS, frozenset(), HYBRID, MINICPM_4_7_VISION, False, 0), "takes 1-row position_ids"),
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
    "LLaVA": (
        Signature(MINICPM_IRS, frozenset(), frozenset({"key", "value"}), frozenset({"pixel_values"}), False, 0),
        "Closest:",
    ),
}


@pytest.mark.parametrize("name", list(REFUSED))
def test_unsupported_exports_are_refused_with_the_closest_match(name):
    signature, reason = REFUSED[name]
    assert matching(signature) == []
    with pytest.raises(UnsupportedModelError, match="No supported architecture matches this export") as error:
        identify(signature)
    assert reason in str(error.value)
    if name.startswith("MiniCPM-V 4.6") or name.startswith("MiniCPM-OCR"):
        assert "Closest: MiniCPMV4_7ForConditionalGeneration" in str(error.value)


def test_a_missing_required_part_is_named():
    gemma = _signature(Architecture.Gemma4ForConditionalGeneration, lm_inputs=frozenset())
    with pytest.raises(UnsupportedModelError, match=r"Gemma4ForConditionalGeneration: language model lacks \['per_layer_inputs'\]"):
        identify(gemma)


def test_the_signature_reads_back():
    text = str(_signature(Architecture.Lfm3VlForConditionalGeneration))
    assert "no position_ids" in text and "no expert router" in text and "'conv'" in text
