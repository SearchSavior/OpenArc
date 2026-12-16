"""From a ``PreparedPrompt`` to paged language-model steps, on the device.

``PromptEmbedder`` owns the text-embedding IR, the vision encoders and the optional token-level embedding IRs
(``text_embeddings_per_layer``, ``ngram_embeddings``). It fills every input the compiled paged language model takes:

* ``inputs_embeds``: token embeddings of ``prepared.lookup_ids`` with each vision job's rows written to its targets;
* ``position_ids``: ``prepared.position_ids``, continued by ``prepared.decode_positions`` while decoding;
* ``token_type_ids`` and any other ``prepared.token_inputs``: as prepared, zeros for generated tokens;
* ``per_layer_inputs``: the per-layer embedding IR on the lookup ids;
* ``ngram_embeddings``: the n-gram IR, whose history is carried across steps (it runs on CPU: its 64-bit hash is
  exact there only);
* ``deepstack_visual_embeds`` / ``visual_pos_masks``: the deepstack rows of the vision jobs that emit them.

Nothing here depends on the architecture: which inputs exist is read from the compiled IRs.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional

import numpy as np
import openvino as ov

from src.engine.openvino.vlm.encoders import Encoder, load_encoders
from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.ir import IRModel, ir_path
from src.engine.openvino.vlm.paged import PagedLanguageModel, PagedStep
from src.engine.openvino.vlm.preprocess.prepared import PreparedPrompt

logger = logging.getLogger(__name__)

DEEPSTACK = "deepstack_visual_embeds"
VISUAL_MASK = "visual_pos_masks"
PER_LAYER = "per_layer_inputs"
NGRAM = "ngram_embeddings"
TOKEN_TYPES = "token_type_ids"


@dataclass
class EmbeddedPrompt:
    """Device-side inputs of one sequence's prompt, every array aligned to its ``T`` tokens on axis 0 (``deepstack``
    holds one row per ``True`` of ``visual_mask``, in prompt order), and the state decoding continues from."""

    prepared: PreparedPrompt
    inputs_embeds: np.ndarray
    token_inputs: Dict[str, np.ndarray] = field(default_factory=dict)
    visual_mask: Optional[np.ndarray] = None
    deepstack: Optional[np.ndarray] = None
    ngram_history: Optional[np.ndarray] = None

    def __len__(self) -> int:
        return int(self.inputs_embeds.shape[0])

    def step(self, start: int, end: int) -> PagedStep:
        """The paged-model inputs of prompt tokens ``[start, end)``."""
        extra = {name: value[start:end] for name, value in self.token_inputs.items()}
        if self.deepstack is not None:
            mask = self.visual_mask
            extra[VISUAL_MASK] = mask[start:end][None, :]
            first, count = int(mask[:start].sum()), int(mask[start:end].sum())
            layers, _, hidden = self.deepstack.shape
            extra[DEEPSTACK] = self.deepstack[:, first : first + count] if count else np.zeros((layers, 1, hidden), np.float32)
        return PagedStep(self.inputs_embeds[start:end], self.prepared.position_ids[..., start:end], extra)


class PromptEmbedder:
    def __init__(
        self,
        model_dir: str | Path,
        core: ov.Core,
        device: str = "CPU",
        properties: Optional[Mapping[str, Any]] = None,
        encoders: Iterable[str] = (),
        config: Optional[Dict[str, Any]] = None,
    ):
        self.model_dir = Path(model_dir)
        self.core = core
        self.device = device
        self.properties = dict(properties or {})
        self.config = config or {}
        self.text_embeddings = self.compile("text_embeddings")
        self.hidden_size = int(self.text_embeddings.output_shape(self.text_embeddings.output_names[0])[-1].get_length())
        self.encoders: Dict[str, Encoder] = load_encoders(tuple(encoders), self.model_dir, core, device, self.properties, self.hidden_size)
        self.per_layer: Optional[IRModel] = None
        self.ngram: Optional[IRModel] = None
        self.lm_inputs: set[str] = set()
        self.deepstack_layers = 0

    # ------------------------------------------------------------------------------------------ loading
    def compile(self, name: str, device: Optional[str] = None) -> IRModel:
        path = ir_path(self.model_dir, name)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing; export the model with optimum-cli")
        return IRModel(self.core, path, device or self.device, self.properties)

    def bind(self, language_model: PagedLanguageModel) -> None:
        """Compile what the language model's extra inputs need; fail early on inputs nothing can fill."""
        self.lm_inputs = set(language_model.extra_input_names)
        if PER_LAYER in self.lm_inputs:
            self.per_layer = self.compile("text_embeddings_per_layer")
        if NGRAM in self.lm_inputs:
            self.ngram = self.compile("ngram_embeddings", device="CPU")
            self.ngram_context = int(self.ngram.input_shape("ngram_history")[-1].get_length())
            self.ngram_pad = self._ngram_pad()
        if DEEPSTACK in self.lm_inputs:
            self.deepstack_layers = self._deepstack_layers(language_model)
        known = {PER_LAYER, NGRAM, DEEPSTACK, VISUAL_MASK, TOKEN_TYPES}
        unknown = self.lm_inputs - known
        if unknown:
            logger.warning("The language model takes %s; they must come from the preprocessor's token_inputs", sorted(unknown))

    def _ngram_pad(self) -> int:
        """The n-gram history starts as the text EOS token (Qwen4 ``ngram_pad_id``)."""
        text = self.config.get("text_config") or self.config
        eos = text.get("eos_token_id", self.config.get("eos_token_id"))
        if isinstance(eos, (list, tuple)):
            eos = eos[0] if eos else None
        if eos is None or int(eos) < 0:
            raise ValueError("The n-gram embeddings need text_config.eos_token_id to pad their history")
        return int(eos)

    def _deepstack_layers(self, language_model: PagedLanguageModel) -> int:
        dim = language_model._ports[DEEPSTACK].get_partial_shape()[0]
        if dim.is_static:
            return dim.get_length()
        for encoder in self.encoders.values():
            for model in encoder.models.values():
                if "deepstack_feature_lists" in model.output_names:
                    out = model.output_shape("deepstack_feature_lists")[0]
                    if out.is_static:
                        return out.get_length()
        indexes = (self.config.get("vision_config") or {}).get("deepstack_visual_indexes")
        if indexes:
            return len(indexes)
        raise ValueError("Cannot tell how many deepstack layers the language model takes")

    # ------------------------------------------------------------------------------------------ embedding
    def embed_tokens(self, ids: np.ndarray) -> np.ndarray:
        out = self.text_embeddings.first_output(input=np.asarray(ids, dtype=np.int64).reshape(1, -1))
        return out.reshape(-1, out.shape[-1]).astype(np.float32, copy=False)

    def per_layer_inputs(self, ids: np.ndarray) -> np.ndarray:
        out = self.per_layer.first_output(input_ids=np.asarray(ids, dtype=np.int64).reshape(1, -1))  # [1, n, layers, dim]
        return out.reshape(out.shape[1], 1, *out.shape[2:])

    def ngram_embeddings(self, ids: np.ndarray, history: np.ndarray):
        out = self.ngram(input_ids=np.asarray(ids, dtype=np.int64).reshape(1, -1), ngram_history=history)
        embeds = out["ngram_embeddings"]  # [1, n, layers, dim]
        return embeds.reshape(embeds.shape[1], 1, *embeds.shape[2:]), out["new_ngram_history"]

    def embed(self, prepared: PreparedPrompt) -> EmbeddedPrompt:
        """Run the prompt's embedding lookups and vision jobs."""
        embeds = self.embed_tokens(prepared.lookup_ids).copy()
        total = embeds.shape[0]
        stacks: List[tuple] = []
        for job in prepared.jobs:
            encoder = self.encoders.get(job.encoder)
            if encoder is None:
                raise VisionInputError(f"This export has no {job.encoder!r} vision encoder")
            out = encoder(job)
            if out.features.shape[0] != job.targets.shape[0]:
                raise VisionInputError(
                    f"The {job.modality} encoder produced {out.features.shape[0]} rows for {job.targets.shape[0]} prompt tokens"
                )
            embeds[job.targets] = out.features
            if out.deepstack is not None:
                stacks.append((job.targets, out.deepstack))
        prompt = EmbeddedPrompt(prepared, embeds)
        for name, value in prepared.token_inputs.items():
            if name in self.lm_inputs:
                prompt.token_inputs[name] = np.asarray(value)
        if TOKEN_TYPES in self.lm_inputs and TOKEN_TYPES not in prompt.token_inputs:
            prompt.token_inputs[TOKEN_TYPES] = np.zeros((total, 1), dtype=np.int64)
        if self.per_layer is not None:
            prompt.token_inputs[PER_LAYER] = self.per_layer_inputs(prepared.lookup_ids)
        if self.ngram is not None:
            history = np.full((1, self.ngram_context), self.ngram_pad, dtype=np.int64)
            prompt.token_inputs[NGRAM], prompt.ngram_history = self.ngram_embeddings(prepared.input_ids, history)
        if DEEPSTACK in self.lm_inputs:
            prompt.visual_mask = np.zeros(total, dtype=bool)
            if stacks:
                targets = np.concatenate([t for t, _ in stacks])
                rows = np.concatenate([s for _, s in stacks], axis=1)
                if rows.shape[0] != self.deepstack_layers:
                    raise VisionInputError(f"The vision encoder gives {rows.shape[0]} deepstack layers, the language model takes {self.deepstack_layers}")
                prompt.visual_mask[targets] = True
                prompt.deepstack = rows[:, np.argsort(targets, kind="stable")]
            else:
                if prepared.jobs:
                    raise VisionInputError("The language model takes deepstack features the vision encoder does not produce")
                prompt.deepstack = np.zeros((self.deepstack_layers, 0, self.hidden_size), dtype=np.float32)
        return prompt

    def decode_step(self, prompt: EmbeddedPrompt, token_ids: np.ndarray, past_len: int) -> PagedStep:
        """Inputs of generated ``token_ids`` following ``past_len`` processed tokens; advances the sequence state."""
        ids = np.asarray(token_ids, dtype=np.int64).reshape(-1)
        count = ids.shape[0]
        extra: Dict[str, np.ndarray] = {}
        for name, value in prompt.token_inputs.items():
            if name in (PER_LAYER, NGRAM):
                continue
            extra[name] = np.zeros((count, *value.shape[1:]), dtype=value.dtype)
        if self.per_layer is not None:
            extra[PER_LAYER] = self.per_layer_inputs(ids)
        if self.ngram is not None:
            extra[NGRAM], prompt.ngram_history = self.ngram_embeddings(ids, prompt.ngram_history)
        if DEEPSTACK in self.lm_inputs:
            extra[VISUAL_MASK] = np.zeros((1, count), dtype=bool)
            extra[DEEPSTACK] = np.zeros((self.deepstack_layers, 1, self.hidden_size), dtype=np.float32)
        return PagedStep(self.embed_tokens(ids), prompt.prepared.decode_positions(past_len, count), extra)

    def release(self) -> None:
        self.text_embeddings.release()
        for encoder in self.encoders.values():
            encoder.release()
        for model in (self.per_layer, self.ngram):
            if model is not None:
                model.release()
