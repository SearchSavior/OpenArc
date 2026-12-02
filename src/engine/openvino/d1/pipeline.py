"""The System One pipeline on OpenVINO: d1 requests in, typed answers out, in shared forward passes.

    pipeline = D1Pipeline("models/d1-2B-int8", device="CPU")
    pipeline.system_one([SystemOneInput(state="...", questions={...})])

A request is prepared on its own (`prepare`: its questions checked against the checkpoint, its media decoded), so a
bad one fails alone; prepared requests then run together (`run`): their media are encoded, pictures of one size
together, and their rows are packed side by side, with no padding, into passes of the language graph under a token
budget; every answer is read off its slots.
"""

from __future__ import annotations

import ctypes
import json
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from src.engine.openvino.d1 import answers as A
from src.engine.openvino.d1 import media as M
from src.engine.openvino.d1 import paged
from src.engine.openvino.d1 import prompt as P
from src.engine.openvino.d1.tokenizer import D1Tokenizer
from src.server.schemas.modeling.contract_d1 import (
    BoxesQuestion,
    BoxQuestion,
    ChoiceQuestion,
    NoulQuestion,
    NumberQuestion,
    OV_SystemOneConfig,
    ScoreQuestion,
    SpokenInstructions,
    SystemOneInput,
    VideoFrames,
)

PARTS = ("text_embeddings", "language", "vision_embeddings", "audio_encoder")
# after a call whose largest pass held more tokens than these, glibc's free memory is trimmed and the plugin's
# buffers are released (`D1Pipeline._release_memory`); smaller calls skip them: they would cost 10 to 30 ms
TRIM_TOKENS, RELEASE_TOKENS = 512, 2048
# the most tokens a pass packs: activations grow with it, throughput does not past a few thousand (d1-2B int8 on 4
# cores: 256 states at 2.0 a second with 4096 or 16384, peaks of 5.3 and 8.3 GB); a longer row runs alone
TOKEN_BUDGET = 4096
# the most patches a vision encoder call reads: pictures and videos of one patch grid are encoded together up to it
VISION_PATCHES = 32768


def _glibc():
    try:
        libc = ctypes.CDLL("libc.so.6")
        return libc if hasattr(libc, "malloc_trim") else None
    except OSError:  # not glibc: nothing to trim
        return None


_LIBC = _glibc()


@dataclass
class Prepared:
    """One request, ready to run: its questions, decoded media and options."""

    state: Any
    names: list[str]
    questions: list
    media: list[M.MediaItem]  # the request's media, in prompt order
    spoken: dict[int, M.MediaItem]  # each spoken question's clip, by question index
    options: OV_SystemOneConfig
    readouts: list[tuple] = field(default_factory=list)  # each question's slot readouts, in slot order
    rows: list[P.Row] = field(default_factory=list)
    positions: dict[int, P.StatePositions] = field(default_factory=dict)  # by row index, for reads


class D1Pipeline:
    """A d1 checkpoint exported for OpenVINO (`export.py`), compiled on `device`."""

    def __init__(self, model_dir: str | Path, device: str = "CPU", properties: dict | None = None,
                 token_budget: int = TOKEN_BUDGET):
        import openvino as ov

        self.dir = Path(model_dir)
        self.config = json.loads((self.dir / "config.json").read_text())
        self.tok = D1Tokenizer.from_dir(self.dir)
        self.settings = P.Settings.from_config(self.config)
        self.vocab = P.Vocabulary(self.tok, self.settings)
        self.media_settings = M.MediaSettings.from_dir(self.dir)
        self.logmel = M.LogMel(self.media_settings.audio) if self.media_settings.audio else None
        calibration = self.dir / "calibration.json"
        self.calibration = A.Calibration.load(calibration) if calibration.exists() else None
        self.token_budget = token_budget
        self.max_tokens = self.config.get("text_config", {}).get("max_position_embeddings", 128000)
        self.media_ids = {kind: self.tok.token_id(self.media_settings.tokens[kind]) for kind in M.KINDS}

        core = ov.Core()
        properties = properties or {}
        self.compiled = {}
        for part in PARTS:
            path = self.dir / f"openvino_{part}_model.xml"
            if not path.exists():
                continue
            if part == "language":  # its attention on PagedAttention, the cache at the inference precision
                text = self.config["text_config"]
                model = paged.read_model(core, path, text["num_key_value_heads"], text["head_dim"])
                precision = properties.get("INFERENCE_PRECISION_HINT") or core.get_property(
                    device, "INFERENCE_PRECISION_HINT")
                self.compiled[part] = core.compile_model(model, device, {"KV_CACHE_PRECISION": precision,
                                                                         **properties})
            else:
                self.compiled[part] = core.compile_model(str(path), device, properties)
        for required in ("text_embeddings", "language", "vision_embeddings"):
            if required not in self.compiled:
                raise FileNotFoundError(f"{self.dir} has no openvino_{required}_model.xml: export it with "
                                        "src.engine.openvino.d1.export")
        if self.logmel is not None and "audio_encoder" not in self.compiled:
            raise FileNotFoundError(f"{self.dir} has no openvino_audio_encoder_model.xml")
        self.requests = {part: model.create_infer_request() for part, model in self.compiled.items()}
        cache = self.compiled["language"].input("value_cache")  # [blocks, kv heads, block size, head dim]
        self._cache_type, self._cache_block = cache.get_element_type(), [d.get_length() for d in
                                                                         list(cache.get_partial_shape())[1:]]
        self.block_size = self._cache_block[1]
        self._lock = threading.Lock()

    @property
    def audio(self) -> bool:
        return self.logmel is not None

    # ----------------------------------------------------------------- prepare

    def prepare(self, request: SystemOneInput, options: OV_SystemOneConfig | None = None) -> Prepared:
        """`request` checked against this checkpoint and its media decoded; a bad request raises ValueError."""
        options = options or OV_SystemOneConfig()
        names, questions = list(request.questions), list(request.questions.values())
        for name, q in zip(names, questions):
            try:
                self._check(q)
            except ValueError as exc:
                raise ValueError(f"question {name!r}: {exc}") from None
        media = self._media(request)
        if any(isinstance(q, (BoxQuestion, BoxesQuestion)) for q in questions):
            pictures = sum(item.kind == "image" for item in media)
            if pictures != 1:
                raise ValueError(f"a box or boxes question reads exactly one picture; this request has {pictures}")
        spoken = {i: self._clip(q.instructions.input_audio) for i, q in enumerate(questions)
                  if isinstance(q.instructions, SpokenInstructions)}
        prepared = Prepared(request.state, names, questions, media, spoken, options,
                            [P.slots(self.vocab, q) for q in questions])
        self._layout(prepared)
        return prepared

    def _check(self, q) -> None:
        if isinstance(q.instructions, SpokenInstructions) and not self.audio:
            raise ValueError("this model takes no audio: spoken questions need d1-Omni")
        if isinstance(q, BoxesQuestion) and q.max is not None and q.max > self.settings.most_blocks:
            raise ValueError(f'"max" is at most {self.settings.most_blocks} on this model')

    def _media(self, request: SystemOneInput) -> list[M.MediaItem]:
        """The request's media in prompt order: images, videos, audio, then `files` as listed."""
        s = self.media_settings
        items = [M.image_item(M.open_image(M.decode(x)[1]), s) for x in request.images]
        for video in request.videos:
            if isinstance(video, VideoFrames):
                items.append(M.video_item([M.open_image(M.decode(f)[1]) for f in video.frames], video.fps, s))
            else:
                items.append(M.video_item(*M.read_video(M.decode(video)[1]), s))
        items += [self._audio_item(M.decode(x)[1]) for x in request.audio]
        for x in request.files:
            content_type, data = M.decode(x)
            kind = M.kind_of(content_type)
            if kind == "image":
                items.append(M.image_item(M.open_image(data), s))
            elif kind == "video":
                items.append(M.video_item(*M.read_video(data), s))
            else:
                items.append(self._audio_item(data))
        return items

    def _audio_item(self, data: bytes) -> M.MediaItem:
        if not self.audio:
            raise M.MediaError("this model takes no audio: audio needs d1-Omni")
        return M.audio_item(*M.read_audio(data), self.media_settings, self.logmel)

    def _clip(self, clip) -> M.MediaItem:
        data = clip.data if clip.data.startswith("data:") else f"data:audio/{clip.format};base64,{clip.data}"
        return self._audio_item(M.decode(data)[1])

    def _layout(self, req: Prepared) -> None:
        """The request's rows: its state and media once a row, its questions `set_size` at a time."""
        prefix = P.prefix_text(self.tok, req.state, "".join(item.markup for item in req.media))
        header = P.question_header(req.state)
        suffixes, offsets = [], []
        for i, q in enumerate(req.questions):
            text, slots = P.suffix(self.vocab, q)
            if i in req.spoken:
                text = text.replace(P.SPOKEN, req.spoken[i].markup)
            suffixes.append(text)
            offsets.append(slots)
        size = req.options.set_size or self.settings.set_size
        for first in range(0, len(req.questions), size):
            group = range(first, min(first + size, len(req.questions)))
            reads = any(P.is_read(req.questions[k]) for k in group)
            ids, state, question, ends, token_offsets, text = P.pack(
                self.tok, prefix, [suffixes[k] for k in group], header, [offsets[k] for k in group], reads)
            if len(ids) > self.max_tokens:
                raise ValueError(f"a request reads {len(ids)} tokens, past the model's {self.max_tokens}")
            row = P.Row(first, ids, state, question, ends,
                        media=req.media + [req.spoken[k] for k in group if k in req.spoken])
            if reads:
                req.positions[len(req.rows)] = P.state_positions(self.tok, req.state, prefix, text, token_offsets)
            req.rows.append(row)

    # --------------------------------------------------------------------- run

    def system_one(self, requests: Sequence[SystemOneInput], options: OV_SystemOneConfig | None = None) -> list[dict]:
        """Each request's `{"answers": {name: answer}, "usage": {...}}`."""
        return self.run([self.prepare(r, options) for r in requests])

    def run(self, requests: Sequence[Prepared]) -> list[dict]:
        slots_of = {}  # (request, question) -> each slot's readout result, in order
        with self._lock:
            passes = self._passes(requests)
            try:
                features = self._encode_media(requests)
                for keys in passes:
                    self._forward(requests, keys, features, slots_of)
            finally:
                largest = max((sum(len(requests[i].rows[r].ids) for i, r in keys) for keys in passes), default=0)
                if largest > TRIM_TOKENS:
                    self._release_memory(plugin=largest > RELEASE_TOKENS)
        out = []
        for i, req in enumerate(requests):
            answers = {name: self._answer(req, k, slots_of[(i, k)]) for k, name in enumerate(req.names)}
            out.append({"answers": answers,
                        "usage": {"input_tokens": sum(len(row.ids) for row in req.rows), "output_tokens": 0}})
        return out

    def _release_memory(self, plugin: bool) -> None:
        """Hand back what a call held: glibc's free memory in its arenas, and with `plugin` the intermediate buffers
        the plugin keeps sized for the largest pass it ran (about 1 GB after a 5K-token state)."""
        if plugin:
            for compiled in self.compiled.values():
                compiled.release_memory()
        if _LIBC is not None:
            _LIBC.malloc_trim(0)

    def _passes(self, requests: Sequence[Prepared]) -> list[list[tuple[int, int]]]:
        """The rows, as (request, row), packed into passes of at most `token_budget` tokens in request order: a
        request's rows share a pass unless they alone pass the budget, and a row past it has a pass of its own."""
        passes: list[list[tuple[int, int]]] = [[]]
        size = 0
        for i, req in enumerate(requests):
            lengths = [len(row.ids) for row in req.rows]
            if passes[-1] and size + sum(lengths) > self.token_budget:
                passes.append([])
                size = 0
            for r, length in enumerate(lengths):
                if passes[-1] and size + length > self.token_budget:
                    passes.append([])
                    size = 0
                passes[-1].append((i, r))
                size += length
        return [keys for keys in passes if keys]

    def _encode_media(self, requests: Sequence[Prepared]) -> dict[int, np.ndarray]:
        """Every media item's features [tokens, D], by `id(item)`. Pictures and videos of one patch grid go through
        the vision encoder together, up to `VISION_PATCHES` patches a call; clips one at a time."""
        items = list({id(item): item for req in requests for row in req.rows for item in row.media}.values())
        features: dict[int, np.ndarray] = {}
        for item in items:
            if item.kind == "audio":
                out = self.requests["audio_encoder"].infer([item.inputs])[0]
                features[id(item)] = np.array(out).reshape(-1, out.shape[-1])
        grids: dict[tuple, list[M.MediaItem]] = {}
        for item in items:
            if item.kind != "audio":
                grids.setdefault(item.inputs.shape[1:], []).append(item)
        for (height, width, _), group in grids.items():
            per_call = max(1, VISION_PATCHES // (height * width))  # patch grids (a picture is one) a call reads
            chunk: list[M.MediaItem] = []
            for item in group + [None]:
                if item is None or (chunk and sum(len(c.inputs) for c in chunk) + len(item.inputs) > per_call):
                    if chunk:
                        out = np.array(self.requests["vision_embeddings"].infer(
                            [np.concatenate([c.inputs for c in chunk])])[0])
                        split = np.cumsum([len(c.inputs) for c in chunk])[:-1]
                        for c, part in zip(chunk, np.split(out, split)):
                            features[id(c)] = part.reshape(-1, part.shape[-1])
                    chunk = []
                if item is not None:
                    chunk.append(item)
        return features

    def _attention_inputs(self, rows: list[P.Row], offsets: np.ndarray) -> dict:
        """The PagedAttention layouts of a pass (`paged.layouts`) as language graph inputs, with the cache."""
        import openvino as ov

        layouts = paged.layouts([(offset, len(row.ids), row.state_length, row.question_ids)
                                 for offset, row in zip(offsets, rows)], self.block_size)
        inputs = {f"{kind}_{name}": value for kind, layout in layouts.items()
                  for name, value in layout.inputs(int(offsets[-1])).items()}
        del inputs["window_token_type_ids"]  # sliding layers are causal
        # scratch the pass writes before it reads (a few MB): every layer shares it, nothing outlives the pass
        shape = [max(layout.blocks for layout in layouts.values()), *self._cache_block]
        return {**inputs, "key_cache": ov.Tensor(self._cache_type, shape),
                "value_cache": ov.Tensor(self._cache_type, shape)}

    def _forward(self, requests: Sequence[Prepared], keys: list[tuple[int, int]], features: dict, slots_of: dict):
        """One pass over rows packed side by side: the language graph's logits at every answer slot and hidden
        states."""
        rows = [requests[i].rows[r] for i, r in keys]
        lengths = [len(row.ids) for row in rows]
        offsets = np.cumsum([0] + lengths)  # each row's first token, then the pass's size
        ids = np.concatenate([np.asarray(row.ids, dtype=np.int64) for row in rows])[None]
        embeds = np.array(self.requests["text_embeddings"].infer([ids])[0], dtype=np.float32)
        for b, row in enumerate(rows):
            for kind in M.KINDS:
                items = [item for item in row.media if item.kind == kind]
                if not items:
                    continue
                values = np.concatenate([features[id(item)] for item in items])
                at = offsets[b] + np.flatnonzero(np.asarray(row.ids) == self.media_ids[kind])
                if len(at) != len(values):
                    raise RuntimeError(f"{len(at)} {kind} placeholders for {len(values)} features")
                embeds[0, at] = values
        slots = [(b, key, k, end) for b, (key, row) in enumerate(zip(keys, rows))
                 for k, ends in enumerate(row.ends) for end in ends]
        out = self.requests["language"].infer({
            "inputs_embeds": embeds,
            "row_ids": np.repeat(np.arange(len(rows), dtype=np.int64), lengths)[None],
            "position_ids": np.concatenate([np.arange(n, dtype=np.int64) for n in lengths])[None],
            "slot_index": np.array([offsets[b] + end for b, _, _, end in slots], dtype=np.int64),
            **self._attention_inputs(rows, offsets)}, share_inputs=True)
        logits, hidden = out["logits"], out["last_hidden_state"][0]
        for j, (b, (i, r), k, end) in enumerate(slots):
            q_index = rows[b].first + k
            q = requests[i].questions[q_index]
            got = slots_of.setdefault((i, q_index), [])
            readout = requests[i].readouts[q_index][len(got)]
            if isinstance(readout, P.Codes):
                got.append(A.option_probabilities(readout, logits[j], self.calibration))
            else:  # a read's start, then its end: both read when the end arrives
                got.append(hidden[offsets[b] + end].copy())
                if len(got) == 2:
                    positions = requests[i].positions[r]
                    valid = np.array(positions.pointer_mask)
                    cap = P.SPAN_CAPS[q.type]
                    states = hidden[offsets[b]:offsets[b] + len(valid)]
                    span_logits = A.span_logits(got[0], got[1], states, valid)
                    (first, last), found = A.best_span(span_logits, cap)
                    slots_of[(i, q_index)] = {**positions.read(first, last, cap), "found": found}

    # ------------------------------------------------------------------ answer

    def _answer(self, req: Prepared, k: int, got) -> dict:
        q, cal, opts = req.questions[k], self.calibration, req.options
        if P.is_read(q):
            context = P.state_text(req.state) if req.state is not None else ""
            return A.read_answer(q.type, getattr(q, "unit", None), got, context, cal)
        if isinstance(q, NumberQuestion):
            return A.estimate_answer(P.estimate_grid(q), q.unit, got[0], cal)
        if isinstance(q, BoxQuestion):
            return A.box_answer(got, cal, self.settings.box_edges)
        if isinstance(q, BoxesQuestion):
            return A.boxes_answer(got, cal, self.settings.box_edges)
        if isinstance(q, ChoiceQuestion) and q.multiple:
            return A.multiple_answer(q.criteria, [p[0] for p in got], cal)
        if isinstance(q, ChoiceQuestion):
            return A.choice_answer(q.criteria, got[0], opts.abstain_below)
        if isinstance(q, ScoreQuestion):
            return A.score_answer(q.criteria, got[0], opts.score_readout)
        if isinstance(q, NoulQuestion):
            return A.noul_answer(got[0])
        raise TypeError(f"unknown question {type(q).__name__}")
