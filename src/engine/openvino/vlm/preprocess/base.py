"""Base of the per-architecture preprocessors: chat template -> media expansion -> token ids -> ``PreparedPrompt``.

A preprocessor reads only the checkpoint's JSON and tokenizer files (``config.json``, ``tokenizer.json``,
``tokenizer_config.json``, the chat template and the image / video processor configs). It imports neither
transformers nor OpenVINO, so it can be built and tested from Hub files alone.

Flow of ``__call__``:

1. ``render``: the chat template renders the messages; control tokens inside user content are marked, so they stay
   text (see ``chat_template``).
2. ``expand``: the architecture processes the media into pixels and replaces each media placeholder the template
   wrote with the exact token run of that image or video.
3. ``encode``: the expanded prompt is tokenized; marked spans become plain text.
4. ``plan``: the architecture finds the media runs in the ids by its token-id enum (``text.vocab``) and builds the
   vision jobs, position ids and other language-model inputs.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Callable, ClassVar, Dict, List, Mapping, Optional, Sequence, Tuple, Type

import numpy as np

from src.engine.openvino.vlm.errors import VisionInputError
from src.engine.openvino.vlm.preprocess.media import Video, to_rgb
from src.engine.openvino.vlm.preprocess.prepared import PreparedPrompt
from src.engine.openvino.vlm.text.chat_template import MARK_END, MARK_START, ChatTemplate, RenderedPrompt
from src.engine.openvino.vlm.text.tokenizer import Tokenizer
from src.engine.openvino.vlm.text.vocab import Vocab

_UNMARKED = f"(?<!{MARK_START})"


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def processor_configs(model_dir: Path) -> Tuple[Dict[str, Any], Dict[str, Any], Dict[str, Any]]:
    """(processor, image processor, video processor) configs, wherever the checkpoint keeps them."""
    processor = read_json(model_dir / "processor_config.json")
    image = processor.get("image_processor") or read_json(model_dir / "preprocessor_config.json")
    video = processor.get("video_processor") or read_json(model_dir / "video_preprocessor_config.json")
    return processor, dict(image), dict(video)


def first_int(value: Any) -> Optional[int]:
    if isinstance(value, (list, tuple)):
        value = value[0] if value else None
    return None if value is None else int(value)


def runs(mask: np.ndarray) -> List[Tuple[int, int]]:
    """``[start, end)`` of each run of True in ``mask``."""
    padded = np.concatenate([[False], np.asarray(mask, dtype=bool), [False]])
    edges = np.flatnonzero(padded[1:] != padded[:-1])
    return [(int(a), int(b)) for a, b in zip(edges[::2], edges[1::2])]


def split_positions(positions: np.ndarray, counts: Sequence[int], what: str) -> List[np.ndarray]:
    """Cut the ordered ``positions`` of one placeholder token into consecutive groups of ``counts``."""
    if int(sum(counts)) != positions.shape[0]:
        raise VisionInputError(f"The prompt holds {positions.shape[0]} {what} tokens, the media need {int(sum(counts))}")
    out, start = [], 0
    for count in counts:
        out.append(positions[start : start + int(count)])
        start += int(count)
    return out


class Preprocessor:
    """Base class; subclasses implement ``expand`` and ``plan``. ``architecture`` (``architecture.Architecture``)
    names the checkpoint's token-id enum (``self.vocab``, verified against its tokenizer here) and position layout."""

    #: ``vocab`` members whose ids must never appear in a prompt given as raw ids without media.
    media_tokens: ClassVar[Tuple[str, ...]] = ("IMAGE_PAD", "VIDEO_PAD")

    def __init__(self, model_dir: str | Path, architecture: Any, tokenizer: Optional[Tokenizer] = None):
        self.model_dir = Path(model_dir)
        self.architecture = architecture
        description = architecture.description
        if type(self) is not description.preprocessor:
            raise TypeError(f"{architecture.name} is preprocessed by {description.preprocessor.__name__}, not {type(self).__name__}")
        self.config: Dict[str, Any] = read_json(self.model_dir / "config.json")
        self.text_config: Dict[str, Any] = self.config.get("text_config") or self.config.get("llm_config") or self.config
        self.vision_config: Dict[str, Any] = self.config.get("vision_config") or {}
        self.tokenizer = tokenizer or Tokenizer.from_model_dir(self.model_dir)
        self.processor_config, self.image_config, self.video_config = processor_configs(self.model_dir)
        self.vocab: Type[Vocab] = description.vocab
        self.vocab.verify(self.tokenizer, self.config)
        #: 0 for 1-D position ids, else the number of rows.
        self.position_rows: int = description.position_rows
        self.template = self.load_template()
        self.setup()

    # ------------------------------------------------------------------------------------------ hooks
    def load_template(self) -> ChatTemplate:
        return ChatTemplate.from_model_dir(self.model_dir, self.tokenizer, self.boundary_tokens())

    def boundary_tokens(self) -> List[str]:
        """Spellings of the ``vocab`` members that are added tokens: message text must never produce their ids."""
        added = self.tokenizer.added_tokens
        return [m.text for m in self.vocab if m.text in added and not m.text.isspace()]

    def setup(self) -> None:
        """Read the architecture's configs; called at the end of ``__init__``."""

    def template_messages(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Messages as this checkpoint's template wants them (HF content items ``{"type": "image"|"video"|"text"}``)."""
        return messages

    def expand(self, text: str, images: List[np.ndarray], videos: List[Video]) -> Tuple[str, Dict[str, Any]]:
        """Process the media and expand their placeholders in the rendered (marked) ``text``."""
        if images or videos:
            raise VisionInputError(f"{type(self).__name__} does not take images or videos")
        return text, {}

    def plan(self, ids: np.ndarray, features: Dict[str, Any]) -> PreparedPrompt:
        """Vision jobs, positions and language-model inputs for the expanded ``ids``."""
        return PreparedPrompt(ids, self.text_positions(ids.shape[0]), features=features)

    @property
    def suppressed_token_ids(self) -> frozenset:
        """Token ids generation must never pick."""
        return frozenset()

    # ------------------------------------------------------------------------------------------ public API
    def render(self, messages: Sequence[Dict[str, Any]], tools=None, add_generation_prompt: bool = True, **kwargs: Any) -> RenderedPrompt:
        return self.template.render(self.template_messages(list(messages)), tools=tools, add_generation_prompt=add_generation_prompt, **kwargs)

    def __call__(
        self,
        messages: Sequence[Dict[str, Any]],
        images: Sequence[Any] = (),
        videos: Sequence[Any] = (),
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        add_generation_prompt: bool = True,
        **template_kwargs: Any,
    ) -> PreparedPrompt:
        rendered = self.render(messages, tools=tools, add_generation_prompt=add_generation_prompt, **template_kwargs)
        return self.prepare(rendered.text, images, videos)

    def prepare(self, text: str, images: Sequence[Any] = (), videos: Sequence[Any] = ()) -> PreparedPrompt:
        """Prepare an already rendered prompt (control tokens in it are kept unless marked)."""
        images = [to_rgb(image) for image in images]
        videos = [Video.of(video) for video in videos]
        expanded, features = self.expand(text, images, videos)
        ids = np.asarray(self.template.encode(expanded), dtype=np.int64)
        if ids.size == 0:
            raise VisionInputError("The prompt is empty")
        prepared = self.plan(ids, features)
        prepared.text = expanded.replace(MARK_START, "").replace(MARK_END, "")
        prepared.suppressed_token_ids = frozenset(prepared.suppressed_token_ids | self.suppressed_token_ids)
        return prepared

    def from_ids(self, input_ids: Any) -> PreparedPrompt:
        """A prompt given as token ids. It cannot carry media: its pixels are not there."""
        ids = np.asarray(input_ids, dtype=np.int64).reshape(-1)
        for media_id in self.vocab.ids(self.media_tokens):
            if (ids == media_id).any():
                raise VisionInputError(f"input_ids hold {self.vocab.of(media_id).text} tokens; send media as messages, not as raw ids")
        if ids.size == 0:
            raise VisionInputError("input_ids is empty")
        return PreparedPrompt(ids, self.text_positions(ids.shape[0]), suppressed_token_ids=self.suppressed_token_ids)

    # ------------------------------------------------------------------------------------------ helpers
    def text_positions(self, total: int) -> np.ndarray:
        row = np.arange(total, dtype=np.int64)
        return row if not self.position_rows else np.broadcast_to(row, (self.position_rows, total)).copy()

    @staticmethod
    def replace_unmarked(text: str, tokens: Mapping[str, Callable[[], str]]) -> Tuple[str, Dict[str, int]]:
        """Replace every template-written occurrence of the ``tokens`` keys (marked ones come from user text and are
        left alone) by calling its replacement, in prompt order. Returns the new text and the counts."""
        counts = {token: 0 for token in tokens}
        if not tokens:
            return text, counts
        pattern = re.compile(_UNMARKED + "(" + "|".join(re.escape(t) for t in sorted(tokens, key=len, reverse=True)) + ")")

        def sub(match: "re.Match[str]") -> str:
            counts[match.group(1)] += 1
            return tokens[match.group(1)]()

        return pattern.sub(sub, text), counts

    @staticmethod
    def expect_counts(found: int, given: int, what: str) -> None:
        if found != given:
            raise VisionInputError(f"The prompt holds {found} {what} placeholders for {given} {what}s")

    def positions_of(self, ids: np.ndarray, name: str) -> np.ndarray:
        """Positions of the ``vocab`` member ``name`` in ``ids`` (none when the architecture has no such token)."""
        member = self.vocab.get(name)
        return np.zeros(0, dtype=np.int64) if member is None else np.flatnonzero(ids == int(member))


def iterate(values: Sequence[Any], what: str) -> Callable[[], Any]:
    """A callable that returns the next of ``values`` and fails cleanly past the end."""
    iterator = iter(values)

    def next_value() -> Any:
        try:
            return next(iterator)
        except StopIteration:
            raise VisionInputError(f"The prompt holds more {what} placeholders than {what}s") from None

    return next_value
