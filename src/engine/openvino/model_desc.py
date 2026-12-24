"""The models OpenArc's openvino engine runs: one ``ArcModelDesc`` definition per model.

Each ``ArcModelDesc`` member is named after the transformers class of the checkpoints it covers (``config.json``
``architectures``) and defines:

* ``model_type``: the ``ArcModelType`` a model is registered with, equal to its ``config.json`` ``model_type``. It
  selects the definition; ``check_config`` refuses a ``config.json`` that names another model, and the vocab check
  (``Vocab.verify``) one whose token ids differ.
* what its optimum-intel export looks like: the IR files, the language model's extra inputs and cache states, the
  vision encoder's inputs and whether the language model routes tokens to experts. ``validate`` reads these off the
  export's graphs and refuses an export the definition does not admit.
* the parts that run it: its token-id enum, preprocessor, output parser, vision-encoder dataflow, position layout
  and LM head. The runtime looks each of these up here instead of probing the graph for them.

A definition allows what varies between one model's releases (Gemma 4 ships with and without audio, with and
without ``token_type_ids``; Qwen4 with and without its MTP head) as ``optional`` parts.

Vision-language models are the first the engine defines. This module imports neither OpenVINO nor transformers: the
hub tests build preprocessors and parsers from it with nothing but JSON files. ``read_signature`` takes the OpenVINO
objects it inspects.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, AbstractSet, FrozenSet, Iterable, List, Mapping, Optional, Type

from src.engine.openvino.model_type import ArcModelType

from src.engine.openvino.postprocess.parser import Gemma4Parser, HermesParser, MuseGlimmerParser, OutputParser, QwenXMLParser
from src.engine.openvino.preprocess.base import Preprocessor
from src.engine.openvino.preprocess.gemma4 import Gemma4Preprocessor, Gemma4UnifiedPreprocessor
from src.engine.openvino.preprocess.lfm3 import LFM3OmniPreprocessor, LFM3VLPreprocessor
from src.engine.openvino.preprocess.minicpm import MiniCPMV4_7Preprocessor
from src.engine.openvino.preprocess.muse_glimmer import MuseGlimmerPreprocessor
from src.engine.openvino.preprocess.qwen import Qwen3_5Preprocessor, QwenVLPreprocessor
from src.engine.openvino.text.tokenizer import Tokenizer
from src.engine.openvino.text.vocab import (
    Gemma4Vocab,
    LFM3OmniVocab,
    LFM3Vocab,
    MiniCPMV47Vocab,
    MuseGlimmerVocab,
    Qwen35Vocab,
    Qwen3VLVocab,
    Vocab,
)

if TYPE_CHECKING:
    import openvino as ov


class UnsupportedModelError(ValueError):
    """The model is not one the engine defines, or its export is not what its definition says."""


# ================================================================================================ graph vocabulary
class State(str, Enum):
    """Kinds of cache state the stateful language model keeps (its ``ReadValue`` variables), and the paged cache input
    ``SDPAToPagedAttention`` turns each into."""

    KEY = "key"
    VALUE = "value"
    CONV = "conv"
    SSM = "ssm"
    INDEX_KEY = "incomplete_index_key"
    INDEX_ROPE = "incomplete_index_rope"
    BLOCK_INDEX_KEY = "block_index_key"
    PLE_CONV = "ple_conv"

    @property
    def cache(self) -> str:
        return STATE_CACHES[self]


STATE_CACHES = {
    State.KEY: "key_cache",
    State.VALUE: "value_cache",
    State.CONV: "conv_state_table",
    State.PLE_CONV: "conv_state_table",
    State.SSM: "gated_delta_state_table",
    State.INDEX_KEY: "index_key_cache",
    State.INDEX_ROPE: "index_block_rope_cache",
    State.BLOCK_INDEX_KEY: "block_index_keys_cache",
}


class LMInput(str, Enum):
    """Language-model inputs beyond ``inputs_embeds``, ``position_ids`` and the paging inputs. The embedder fills each
    from its registered source (``embedder.SOURCES``)."""

    TOKEN_TYPES = "token_type_ids"
    PER_LAYER = "per_layer_inputs"
    NGRAM = "ngram_embeddings"
    DEEPSTACK = "deepstack_visual_embeds"
    VISUAL_MASK = "visual_pos_masks"


#: Inputs of the stateful language model every architecture has (or the transformation replaces).
COMMON_LM_INPUTS = frozenset({"inputs_embeds", "attention_mask", "position_ids", "beam_idx"})


class LMHead(Enum):
    """The ops from ``logits`` back to the LM-head ``MatMul``, which gets the ``sampled_tokens_indices`` gather."""

    MATMUL = ("MatMul",)
    #: ``tanh(logits / cap) * cap`` (Gemma 4).
    SOFTCAP = ("Multiply", "Tanh", "Divide", "MatMul")
    #: Soft-capping of scaled logits (Muse Glimmer).
    SCALED_SOFTCAP = ("Multiply", "Tanh", "Divide", "Multiply", "MatMul")

    def find(self, logits: "ov.Output") -> "ov.Node":
        """The LM-head ``MatMul`` producing ``logits``; refuses a graph whose head is shaped otherwise."""
        node = logits.get_node().input_value(0).get_node()
        path = []
        for index, kind in enumerate(self.value):
            path.append(node.get_type_name())
            if node.get_type_name() != kind:
                raise UnsupportedModelError(f"The LM head is {' <- '.join(path)}, the description expects {' <- '.join(self.value)}")
            if index + 1 < len(self.value):
                node = node.input_value(0).get_node()
        return node


class Vision(Enum):
    """How a vision job runs through the export's vision IRs (``encoders.ENCODERS``)."""

    #: ``vision_embeddings`` once, with the job's tensors as its inputs.
    SINGLE = "single"
    #: Qwen: ``vision_embeddings``, the interpolated ``vision_embeddings_pos`` rows, then ``vision_embeddings_merger``.
    POS_MERGER = "pos_merger"


# ================================================================================================ descriptions
@dataclass(frozen=True)
class Parts:
    """Names a graph must have (``required``) and may have (``optional``); nothing else."""

    required: FrozenSet[str]
    optional: FrozenSet[str] = frozenset()

    def admits(self, found: AbstractSet[str]) -> bool:
        return self.required <= found <= self.required | self.optional

    def differences(self, found: AbstractSet[str]) -> List[str]:
        out = []
        missing = self.required - found
        extra = found - self.required - self.optional
        if missing:
            out.append(f"lacks {_names(missing)}")
        if extra:
            out.append(f"has unexpected {_names(extra)}")
        return out


def _names(values: Iterable[str]) -> List[str]:
    return sorted(getattr(v, "value", v) for v in values)


def parts(*required: str, optional: Iterable[str] = ()) -> Parts:
    return Parts(frozenset(required), frozenset(optional))


@dataclass(frozen=True)
class Signature:
    """What ``read_signature`` finds in an export."""

    irs: FrozenSet[str]
    lm_inputs: FrozenSet[str]
    states: FrozenSet[str]
    vision_inputs: FrozenSet[str]
    router: bool
    #: Rows of the stateful language model's ``position_ids`` (0: [batch, T]); ``None`` when it takes none.
    position_rows: Optional[int]

    def __str__(self) -> str:
        positions = "no position_ids" if self.position_rows is None else f"{self.position_rows or 1}-row position_ids"
        return (
            f"IRs {_names(self.irs)}, language-model inputs {_names(self.lm_inputs)}, states {_names(self.states)}, "
            f"{positions}, vision inputs {_names(self.vision_inputs)}, {'with' if self.router else 'no'} expert router"
        )


@dataclass(frozen=True)
class _Definition:
    """The fields of an ``ArcModelDesc`` member (reached on the member itself)."""

    #: The registration ``model_type``: ``config.json`` ``model_type`` of the model's checkpoints.
    model_type: ArcModelType
    # ---------------------------------------------------------------- the export (load-time checks)
    #: ``openvino_<name>_model.xml`` files.
    irs: Parts
    #: Language-model inputs besides ``COMMON_LM_INPUTS`` (``LMInput`` values).
    lm_inputs: Parts
    #: ``State`` kinds of the language model's cache.
    states: Parts
    #: Inputs of ``openvino_vision_embeddings_model.xml``.
    vision_inputs: Parts
    #: Whether the language model routes tokens to experts (a ``TopK``); ``None``: either.
    router: Optional[bool]
    # ---------------------------------------------------------------- the parts that run it
    vocab: Type[Vocab]
    preprocessor_class: Type[Preprocessor]
    parser: Type[OutputParser]
    vision: Vision
    #: 0: positions are [T]; n: [n, T] (M-RoPE). The stateful export takes them in this layout (with a batch axis).
    position_rows: int
    lm_head: LMHead = LMHead.MATMUL
    #: Whether the stateful export takes ``position_ids`` (LFM3's does not; its paged model does, 1-D).
    stateful_positions: bool = True
    #: What the export holds that OpenArc does not run (shown in logs).
    unused_irs: FrozenSet[str] = field(default=frozenset(), compare=False)

    def differences(self, signature: Signature) -> List[str]:
        """Why ``signature`` is not this definition's export (empty when it is)."""
        out = []
        for what, spec, found in (
            ("IRs", self.irs, signature.irs),
            ("language model", self.lm_inputs, signature.lm_inputs),
            ("cache states", self.states, signature.states),
            ("vision encoder", self.vision_inputs, signature.vision_inputs),
        ):
            out += [f"{what} {d}" for d in spec.differences(found)]
        if self.router is not None and self.router != signature.router:
            out.append("routes to experts" if signature.router else "has no expert router")
        expected = self.position_rows if self.stateful_positions else None
        if signature.position_rows != expected:
            have = "no position_ids" if signature.position_rows is None else f"{signature.position_rows or 1}-row position_ids"
            want = "none" if expected is None else f"{expected or 1} row(s)"
            out.append(f"takes {have}, expected {want}")
        return out

    def matches(self, signature: Signature) -> bool:
        return not self.differences(signature)


_BASE_IRS = ("language", "text_embeddings", "vision_embeddings")
_QWEN_IRS = (*_BASE_IRS, "vision_embeddings_merger", "vision_embeddings_pos")
_KV = (State.KEY, State.VALUE)
_HYBRID = (*_KV, State.CONV, State.SSM)
_QSA = (State.INDEX_KEY, State.INDEX_ROPE, State.BLOCK_INDEX_KEY)
_QWEN_VISION = parts("hidden_states")
_GEMMA4_VISION = parts("pixel_values", "image_position_ids")

QWEN3_5 = dict(
    irs=parts(*_QWEN_IRS),
    lm_inputs=parts(),
    states=parts(*_HYBRID),
    vision_inputs=_QWEN_VISION,
    vocab=Qwen35Vocab,
    preprocessor_class=Qwen3_5Preprocessor,
    parser=QwenXMLParser,
    vision=Vision.POS_MERGER,
    position_rows=4,
)
#: Qwen4-Exp; transformers' ``Qwen4MoeForConditionalGeneration`` derives from it (same graphs, other defaults).
QWEN4_EXP = dict(
    QWEN3_5,
    irs=parts(*_QWEN_IRS, "ngram_embeddings", optional=("mtp",)),
    lm_inputs=parts(LMInput.NGRAM),
    states=parts(*_HYBRID, *_QSA, State.PLE_CONV),
    router=None,
    unused_irs=frozenset({"mtp"}),
)
LFM3_VL = dict(
    irs=parts(*_BASE_IRS),
    lm_inputs=parts(),
    states=parts(*_KV, State.CONV),
    vision_inputs=parts("pixel_values"),
    router=None,
    vocab=LFM3Vocab,
    preprocessor_class=LFM3VLPreprocessor,
    parser=QwenXMLParser,
    vision=Vision.SINGLE,
    position_rows=0,
    stateful_positions=False,
)


class ArcModelDesc(Enum):
    """The models the engine runs, named as transformers names their class. A member's definition fields
    (``_Definition``) are its attributes: ``ArcModelDesc.Gemma4ForConditionalGeneration.vocab``."""

    Qwen3VLForConditionalGeneration = _Definition(
        model_type=ArcModelType.QWEN3_VL,
        irs=parts(*_QWEN_IRS),
        lm_inputs=parts(LMInput.DEEPSTACK, LMInput.VISUAL_MASK),
        states=parts(*_KV),
        vision_inputs=_QWEN_VISION,
        router=None,
        vocab=Qwen3VLVocab,
        preprocessor_class=QwenVLPreprocessor,
        parser=HermesParser,
        vision=Vision.POS_MERGER,
        position_rows=3,
    )
    Qwen3_5ForConditionalGeneration = _Definition(
        model_type=ArcModelType.QWEN3_5,
        **QWEN3_5,
        router=False,
    )
    Qwen3_5MoeForConditionalGeneration = _Definition(
        model_type=ArcModelType.QWEN3_5_MOE,
        **QWEN3_5,
        router=True,
    )
    Qwen4ForConditionalGeneration = _Definition(
        model_type=ArcModelType.QWEN4,
        **{**QWEN3_5, "irs": parts(*_QWEN_IRS, optional=("mtp",)), "states": parts(*_HYBRID, *_QSA)},
        router=None,
        unused_irs=frozenset({"mtp"}),
    )
    Qwen4ExpForConditionalGeneration = _Definition(
        model_type=ArcModelType.QWEN4_EXP,
        **QWEN4_EXP,
    )
    Qwen4MoeForConditionalGeneration = _Definition(
        model_type=ArcModelType.QWEN4_MOE,
        **QWEN4_EXP,
    )
    Gemma4ForConditionalGeneration = _Definition(
        model_type=ArcModelType.GEMMA4,
        irs=parts(*_BASE_IRS, "text_embeddings_per_layer", optional=("audio_embeddings",)),
        lm_inputs=parts(LMInput.PER_LAYER, optional=(LMInput.TOKEN_TYPES,)),
        states=parts(*_KV),
        vision_inputs=_GEMMA4_VISION,
        router=None,
        vocab=Gemma4Vocab,
        preprocessor_class=Gemma4Preprocessor,
        parser=Gemma4Parser,
        vision=Vision.SINGLE,
        position_rows=0,
        lm_head=LMHead.SOFTCAP,
        unused_irs=frozenset({"audio_embeddings"}),
    )
    Gemma4UnifiedForConditionalGeneration = _Definition(
        model_type=ArcModelType.GEMMA4_UNIFIED,
        irs=parts(*_BASE_IRS, optional=("audio_embeddings",)),
        lm_inputs=parts(LMInput.TOKEN_TYPES),
        states=parts(*_KV),
        vision_inputs=_GEMMA4_VISION,
        router=None,
        vocab=Gemma4Vocab,
        preprocessor_class=Gemma4UnifiedPreprocessor,
        parser=Gemma4Parser,
        vision=Vision.SINGLE,
        position_rows=0,
        lm_head=LMHead.SOFTCAP,
        unused_irs=frozenset({"audio_embeddings"}),
    )
    MuseGlimmerForConditionalGeneration = _Definition(
        model_type=ArcModelType.MUSE_GLIMMER,
        irs=parts(*_BASE_IRS),
        lm_inputs=parts(),
        states=parts(*_KV),
        vision_inputs=parts("pixel_values", "image_grid_thw"),
        router=None,
        vocab=MuseGlimmerVocab,
        preprocessor_class=MuseGlimmerPreprocessor,
        parser=MuseGlimmerParser,
        vision=Vision.SINGLE,
        position_rows=0,
        lm_head=LMHead.SCALED_SOFTCAP,
    )
    MiniCPMV4_7ForConditionalGeneration = _Definition(
        model_type=ArcModelType.MINICPMV4_7,
        irs=parts(*_BASE_IRS),
        lm_inputs=parts(),
        states=parts(*_HYBRID),
        # "16x" downsampling (the released config): the encoder takes a window-attention order. MiniCPM-OCR's "4x"
        # exports lack it, MiniCPM-V 4.6's take 1-D positions: neither is this model.
        vision_inputs=parts("pixel_values", "position_ids", "merge_index", "window_index"),
        router=None,
        vocab=MiniCPMV47Vocab,
        preprocessor_class=MiniCPMV4_7Preprocessor,
        parser=QwenXMLParser,
        vision=Vision.SINGLE,
        position_rows=3,
    )
    Lfm3VlForConditionalGeneration = _Definition(
        model_type=ArcModelType.LFM3_VL,
        **LFM3_VL,
    )
    Lfm3OmniForConditionalGeneration = _Definition(
        model_type=ArcModelType.LFM3_OMNI,
        **{
            **LFM3_VL,
            "irs": parts(*_BASE_IRS, "audio_decoder", "audio_encoder", "audio_out_embeddings", "depth_decoder"),
            "vocab": LFM3OmniVocab,
            "preprocessor_class": LFM3OmniPreprocessor,
        },
        unused_irs=frozenset({"audio_decoder", "audio_encoder", "audio_out_embeddings", "depth_decoder"}),
    )

    def __getattr__(self, name: str) -> Any:
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.value, name)

    def preprocessor(self, model_dir: str | Path, tokenizer: Optional[Tokenizer] = None) -> Preprocessor:
        """This model's preprocessor over a checkpoint or export directory's JSON and tokenizer files."""
        return self.preprocessor_class(model_dir, self, tokenizer)

    def check_config(self, config: Mapping[str, Any]) -> None:
        """Refuse a ``config.json`` that names another model than this one (its ``model_type`` and
        ``architectures``)."""
        problems = []
        model_type = config.get("model_type")
        if model_type != self.model_type.value:
            problems.append(f"model_type is {model_type!r}, not {self.model_type.value!r}")
        architectures = config.get("architectures") or []
        if self.name not in architectures:
            problems.append(f"architectures are {architectures}, not [{self.name!r}]")
        if problems:
            raise UnsupportedModelError(f"config.json is not a {self.model_type.value} ({self.name}) checkpoint's: " + "; ".join(problems))

    def validate(self, model_dir: str | Path, core: "ov.Core", language: Optional["ov.Model"] = None) -> Signature:
        """Read the export's graph signature and refuse an export this definition does not admit."""
        signature = read_signature(model_dir, core, language)
        differences = self.differences(signature)
        if differences:
            others = [m.model_type.value for m in matching(signature)]
            hint = f" It looks like a {' / '.join(others)} export." if others else ""
            raise UnsupportedModelError(f"This export is not {self.model_type.value} ({self.name}): {', '.join(differences)}.{hint}")
        return signature

    @classmethod
    def of(cls, model_type: Any) -> "ArcModelDesc":
        """The member registered as ``model_type`` (an ``ArcModelType``, a server ``ModelType`` or its string)."""
        value = str(getattr(model_type, "value", model_type))
        for member in cls:
            if member.model_type.value == value:
                return member
        raise UnsupportedModelError(f"{value!r} is not a model type the openvino engine defines; defined: {', '.join(t.value for t in ArcModelType)}")

    @classmethod
    def named(cls, name: str) -> "ArcModelDesc":
        """The member called ``name`` (a transformers class name)."""
        try:
            return cls[name]
        except KeyError:
            raise UnsupportedModelError(f"{name} is not a model the openvino engine defines; defined: {', '.join(cls.__members__)}") from None


# ================================================================================================ detection
_PAST_KV = re.compile(r"^past_key_values\.\d+\.(key|value)")
_CACHE_PARAMS = re.compile(r"^cache_params\.past\.([a-z_]+?)\.\d+")


def state_kind(variable_id: str) -> str:
    """``past_key_values.3.keypresent.3.key`` -> ``key``; ``cache_params.past.conv.0...`` -> ``conv``."""
    for pattern in (_PAST_KV, _CACHE_PARAMS):
        match = pattern.match(variable_id)
        if match:
            return match.group(1)
    return variable_id


def language_inputs(language: "ov.Model") -> FrozenSet[str]:
    """The stateful language model's inputs beyond ``COMMON_LM_INPUTS``."""
    return frozenset(p.get_any_name() for p in language.inputs) - COMMON_LM_INPUTS


def language_position_rows(language: "ov.Model") -> Optional[int]:
    """Rows of the stateful language model's ``position_ids``: n for [n, batch, T], 0 for [batch, T], ``None``."""
    port = next((p for p in language.inputs if "position_ids" in p.get_names()), None)
    if port is None:
        return None
    shape = port.get_partial_shape()
    if shape.rank.is_static and shape.rank.get_length() == 3 and shape[0].is_static:
        return shape[0].get_length()
    if shape.rank.is_static and shape.rank.get_length() == 2:
        return 0
    raise UnsupportedModelError(f"position_ids {shape} are laid out neither as [batch, T] nor as [rows, batch, T]")


def language_states(language: "ov.Model") -> FrozenSet[str]:
    """The kinds of the stateful language model's cache states."""
    return frozenset(state_kind(v.get_info().variable_id) for v in language.get_variables())


def ir_names(model_dir: str | Path) -> FrozenSet[str]:
    return frozenset(m.group(1) for m in (re.fullmatch(r"openvino_(.+)_model\.xml", p.name) for p in Path(model_dir).iterdir()) if m)


def read_signature(model_dir: str | Path, core: "ov.Core", language: Optional["ov.Model"] = None) -> Signature:
    """The ``Signature`` of an optimum-intel export. ``language`` is its stateful language model, before the paged
    attention transformation (read from ``model_dir`` when not given)."""
    model_dir = Path(model_dir)
    irs = ir_names(model_dir)
    if "language" not in irs:
        raise UnsupportedModelError(f"{model_dir} holds no openvino_language_model.xml; export the model with optimum-cli")
    if language is None:
        language = core.read_model(model_dir / "openvino_language_model.xml")
    if any(op.get_type_name() == "PagedAttentionExtension" for op in language.get_ordered_ops()):
        raise UnsupportedModelError("The language model is already paged; pass the stateful export")
    lm_inputs = language_inputs(language)
    states = language_states(language)
    router = any(op.get_type_name() == "TopK" for op in language.get_ordered_ops())
    vision_inputs: FrozenSet[str] = frozenset()
    if "vision_embeddings" in irs:
        vision = core.read_model(model_dir / "openvino_vision_embeddings_model.xml")
        vision_inputs = frozenset(p.get_any_name() for p in vision.inputs)
    return Signature(irs, lm_inputs, states, vision_inputs, router, language_position_rows(language))


def matching(signature: Signature) -> List["ArcModelDesc"]:
    """The members whose definitions admit ``signature`` (to tell a user what an export they mis-registered is)."""
    return [m for m in ArcModelDesc if m.matches(signature)]


__all__ = [
    "ArcModelDesc",
    "ArcModelType",
    "LMHead",
    "LMInput",
    "Parts",
    "Signature",
    "State",
    "UnsupportedModelError",
    "Vision",
    "matching",
    "read_signature",
]
