"""From a ``PreparedPrompt`` to paged language-model steps, on the device.

``PromptEmbedder`` owns the text-embedding IR, the architecture's vision encoder (``architecture.Vision``) and one
``Source`` per language-model input the export takes beyond ``inputs_embeds`` and ``position_ids``
(``architecture.LMInput``, registered in ``SOURCES``). A step's inputs are:

* ``inputs_embeds``: token embeddings of ``prepared.lookup_ids`` with each vision job's rows written to its targets;
* ``position_ids``: ``prepared.position_ids``, continued by ``prepared.decode_positions`` while decoding;
* what each source gives for the prompt and for every generated token.

Which sources run is decided once, at load, from the inputs ``architecture.detect`` found on the language model.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, ClassVar, Dict, Iterable, List, Mapping, Optional, Tuple

import numpy as np
import openvino as ov

from src.engine.openvino.vlm.architecture import Architecture, LMInput
from src.engine.openvino.vlm.encoders import Encoder, EncoderOutput, load_encoder
from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.ir import IRModel, ir_path
from src.engine.openvino.vlm.paged import PagedStep
from src.engine.openvino.vlm.preprocess.base import first_int, read_json, runs
from src.engine.openvino.vlm.preprocess.prepared import PreparedPrompt, VisionJob

POSITIONS = "position_ids"

Encoded = List[Tuple[VisionJob, EncoderOutput]]


# ================================================================================================ sources
class Source:
    """Fills ``inputs`` of the language model: ``prompt`` computes them for the whole prompt (or a state they are
    cut from), ``chunk`` cuts a prefill step out of it, ``decode`` gives them for generated tokens."""

    inputs: ClassVar[Tuple[LMInput, ...]] = ()

    def __init__(self, embedder: "PromptEmbedder"):
        self.embedder = embedder

    def prompt(self, prepared: PreparedPrompt, encoded: Encoded) -> Any:
        raise NotImplementedError

    def chunk(self, state: Any, start: int, end: int) -> Dict[str, np.ndarray]:
        return {name: value[start:end] for name, value in state.items()}

    def spans(self, state: Any) -> List[Tuple[int, int]]:
        """``[start, end)`` prompt spans a prefill step must not cut."""
        return []

    def decode(self, state: Any, ids: np.ndarray) -> Dict[str, np.ndarray]:
        raise NotImplementedError

    def release(self) -> None:
        pass


class TokenTypes(Source):
    """``token_type_ids`` [T, 1]: the runs of media tokens that attend to each other bidirectionally.

    The preprocessor gives the model's types (Gemma 4: image 1, video 2, text 0; both media types open a run). The
    paged attention kernel attends bidirectionally within runs of exactly 1, so every media token goes in as 1.
    Generated tokens are text (0). A prefill step must hold a run whole (``spans``): the kernel cannot attend to the
    part of a run a later step has not cached yet."""

    inputs = (LMInput.TOKEN_TYPES,)

    def prompt(self, prepared: PreparedPrompt, encoded: Encoded) -> Dict[str, np.ndarray]:
        value = prepared.token_inputs.get(LMInput.TOKEN_TYPES.value)
        if value is None:
            raise VisionInputError("The language model takes token_type_ids the preprocessor did not give")
        media = np.asarray(value).reshape(len(prepared)) != 0
        return {LMInput.TOKEN_TYPES.value: media.astype(np.int64).reshape(-1, 1)}

    def spans(self, state: Dict[str, np.ndarray]) -> List[Tuple[int, int]]:
        return runs(state[LMInput.TOKEN_TYPES.value][:, 0] != 0)

    def decode(self, state: Any, ids: np.ndarray) -> Dict[str, np.ndarray]:
        return {LMInput.TOKEN_TYPES.value: np.zeros((ids.shape[0], 1), dtype=np.int64)}


class PerLayer(Source):
    """``per_layer_inputs`` [T, 1, layers, dim]: ``text_embeddings_per_layer`` on the lookup ids."""

    inputs = (LMInput.PER_LAYER,)

    def __init__(self, embedder: "PromptEmbedder"):
        super().__init__(embedder)
        self.model = embedder.compile("text_embeddings_per_layer")

    def embed(self, ids: np.ndarray) -> np.ndarray:
        out = self.model.first_output(input_ids=np.asarray(ids, dtype=np.int64).reshape(1, -1))  # [1, n, layers, dim]
        return out.reshape(out.shape[1], 1, *out.shape[2:])

    def prompt(self, prepared: PreparedPrompt, encoded: Encoded) -> Dict[str, np.ndarray]:
        return {LMInput.PER_LAYER.value: self.embed(prepared.lookup_ids)}

    def decode(self, state: Any, ids: np.ndarray) -> Dict[str, np.ndarray]:
        return {LMInput.PER_LAYER.value: self.embed(ids)}

    def release(self) -> None:
        self.model.release()


@dataclass
class NgramState:
    embeddings: np.ndarray
    history: np.ndarray


class Ngram(Source):
    """``ngram_embeddings`` [T, 1, layers, dim] from the n-gram IR, whose token history carries across steps. It runs
    on CPU: its 64-bit hash is exact there only. The history starts as the text EOS token (Qwen4 ``ngram_pad_id``)."""

    inputs = (LMInput.NGRAM,)

    def __init__(self, embedder: "PromptEmbedder"):
        super().__init__(embedder)
        self.model = embedder.compile("ngram_embeddings", device="CPU")
        self.context = int(self.model.input_shape("ngram_history")[-1].get_length())
        config = embedder.config
        text = config.get("text_config") or config
        eos = first_int(text.get("eos_token_id", config.get("eos_token_id")))
        if eos is None or eos < 0:
            raise ValueError("The n-gram embeddings need text_config.eos_token_id to pad their history")
        self.pad = eos

    def embed(self, ids: np.ndarray, history: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        out = self.model(input_ids=np.asarray(ids, dtype=np.int64).reshape(1, -1), ngram_history=history)
        embeds = out["ngram_embeddings"]  # [1, n, layers, dim]
        return embeds.reshape(embeds.shape[1], 1, *embeds.shape[2:]), out["new_ngram_history"]

    def prompt(self, prepared: PreparedPrompt, encoded: Encoded) -> NgramState:
        history = np.full((1, self.context), self.pad, dtype=np.int64)
        return NgramState(*self.embed(prepared.input_ids, history))

    def chunk(self, state: NgramState, start: int, end: int) -> Dict[str, np.ndarray]:
        return {LMInput.NGRAM.value: state.embeddings[start:end]}

    def decode(self, state: NgramState, ids: np.ndarray) -> Dict[str, np.ndarray]:
        embeddings, state.history = self.embed(ids, state.history)
        return {LMInput.NGRAM.value: embeddings}

    def release(self) -> None:
        self.model.release()


@dataclass
class DeepstackState:
    mask: np.ndarray  # [T] bool: prompt positions holding vision rows
    rows: np.ndarray  # [layers, mask.sum(), hidden], in prompt order


class Deepstack(Source):
    """``deepstack_visual_embeds`` [layers, N, hidden] and ``visual_pos_masks`` [1, T]: the deepstack rows of the vision
    jobs at the prompt positions they fill. A step without vision rows gets one zero row per layer."""

    inputs = (LMInput.DEEPSTACK, LMInput.VISUAL_MASK)

    def __init__(self, embedder: "PromptEmbedder"):
        super().__init__(embedder)
        self.layers = embedder.encoder.deepstack_layers
        if not self.layers:
            raise ValueError("The language model takes deepstack features the vision encoder does not produce")
        self.hidden = embedder.hidden_size

    def prompt(self, prepared: PreparedPrompt, encoded: Encoded) -> DeepstackState:
        mask = np.zeros(len(prepared), dtype=bool)
        rows = np.zeros((self.layers, 0, self.hidden), dtype=np.float32)
        if encoded:
            targets = np.concatenate([job.targets for job, _ in encoded])
            stacked = np.concatenate([out.deepstack for _, out in encoded], axis=1)
            mask[targets] = True
            rows = stacked[:, np.argsort(targets, kind="stable")]
        return DeepstackState(mask, rows)

    def empty(self, count: int) -> Dict[str, np.ndarray]:
        return {
            LMInput.VISUAL_MASK.value: np.zeros((1, count), dtype=bool),
            LMInput.DEEPSTACK.value: np.zeros((self.layers, 1, self.hidden), dtype=np.float32),
        }

    def chunk(self, state: DeepstackState, start: int, end: int) -> Dict[str, np.ndarray]:
        first, count = int(state.mask[:start].sum()), int(state.mask[start:end].sum())
        if not count:
            return self.empty(end - start)
        return {LMInput.VISUAL_MASK.value: state.mask[None, start:end], LMInput.DEEPSTACK.value: state.rows[:, first : first + count]}

    def decode(self, state: DeepstackState, ids: np.ndarray) -> Dict[str, np.ndarray]:
        return self.empty(ids.shape[0])


#: The source of each language-model input (a source can fill several).
SOURCES: Dict[LMInput, type] = {i: cls for cls in (TokenTypes, PerLayer, Ngram, Deepstack) for i in cls.inputs}


# ================================================================================================ embedder
@dataclass
class EmbeddedPrompt:
    """Device-side state of one sequence's prompt: its embeddings (aligned to its ``T`` tokens) and each source's
    state, which decoding continues from."""

    prepared: PreparedPrompt
    inputs_embeds: np.ndarray
    sources: Dict[Source, Any] = field(default_factory=dict)

    def __len__(self) -> int:
        return int(self.inputs_embeds.shape[0])

    def spans(self) -> List[Tuple[int, int]]:
        """``[start, end)`` prompt spans a prefill step must hold whole (sorted)."""
        return sorted(span for source, state in self.sources.items() for span in source.spans(state))

    def chunk_end(self, start: int, size: int) -> int:
        """End of the prefill step that starts at ``start`` and takes about ``size`` tokens: a span the plain cut
        would split goes to this step whole when the step would otherwise hold nothing before it, else to the next."""
        end = min(len(self), start + size)
        for span_start, span_end in self.spans():
            if span_start < end < span_end:
                return span_end if span_start <= start else span_start
        return end

    def step(self, start: int, end: int) -> PagedStep:
        """The paged-model inputs of prompt tokens ``[start, end)``."""
        inputs = {POSITIONS: self.prepared.position_ids[..., start:end]}
        for source, state in self.sources.items():
            inputs.update(source.chunk(state, start, end))
        return PagedStep(self.inputs_embeds[start:end], inputs)


class PromptEmbedder:
    """:param inputs: The language model's inputs besides ``inputs_embeds`` / ``position_ids`` (``LMInput`` values,
        as ``architecture.detect`` read them off the graph); each gets its ``SOURCES`` entry."""

    def __init__(
        self,
        model_dir: str | Path,
        core: ov.Core,
        architecture: Architecture,
        inputs: Iterable[str] = (),
        device: str = "CPU",
        properties: Optional[Mapping[str, Any]] = None,
    ):
        self.model_dir = Path(model_dir)
        self.core = core
        self.device = device
        self.properties = dict(properties or {})
        self.config = read_json(self.model_dir / "config.json")
        self.architecture = architecture
        self.text_embeddings = self.compile("text_embeddings")
        self.hidden_size = int(self.text_embeddings.output_shape(self.text_embeddings.output_names[0])[-1].get_length())
        self.encoder: Encoder = load_encoder(architecture.description.vision, self.model_dir, core, device, self.properties, self.hidden_size)
        self.inputs = frozenset(LMInput(name) for name in inputs)
        self.sources: List[Source] = [cls(self) for cls in dict.fromkeys(SOURCES[i] for i in sorted(self.inputs))]
        filled = {i for source in self.sources for i in source.inputs}
        if filled != self.inputs:
            raise ValueError(f"The sources fill {sorted(filled)}, the language model takes {sorted(self.inputs)}")

    def compile(self, name: str, device: Optional[str] = None) -> IRModel:
        path = ir_path(self.model_dir, name)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; export the model with optimum-cli")
        return IRModel(self.core, path, device or self.device, self.properties)

    # ------------------------------------------------------------------------------------------ embedding
    def embed_tokens(self, ids: np.ndarray) -> np.ndarray:
        out = self.text_embeddings.first_output(input=np.asarray(ids, dtype=np.int64).reshape(1, -1))
        return out.reshape(-1, out.shape[-1]).astype(np.float32, copy=False)

    def embed(self, prepared: PreparedPrompt) -> EmbeddedPrompt:
        """Run the prompt's embedding lookups, vision jobs and sources."""
        embeds = self.embed_tokens(prepared.lookup_ids).copy()
        encoded: Encoded = []
        for job in prepared.jobs:
            out = self.encoder(job)
            if out.features.shape[0] != job.targets.shape[0]:
                raise VisionInputError(
                    f"The {job.modality} encoder produced {out.features.shape[0]} rows for {job.targets.shape[0]} prompt tokens"
                )
            embeds[job.targets] = out.features
            encoded.append((job, out))
        prompt = EmbeddedPrompt(prepared, embeds)
        for source in self.sources:
            prompt.sources[source] = source.prompt(prepared, encoded)
        return prompt

    def decode_step(self, prompt: EmbeddedPrompt, token_ids: np.ndarray, past_len: int) -> PagedStep:
        """Inputs of generated ``token_ids`` following ``past_len`` processed tokens; advances the sequence state."""
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        inputs = {POSITIONS: prompt.prepared.decode_positions(past_len, ids.shape[0])}
        for source, state in prompt.sources.items():
            inputs.update(source.decode(state, ids))
        return PagedStep(self.embed_tokens(ids), inputs)

    def release(self) -> None:
        self.text_embeddings.release()
        self.encoder.release()
        for source in self.sources:
            source.release()
