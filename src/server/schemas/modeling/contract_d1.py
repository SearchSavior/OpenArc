"""The System One API of Liquid AI's d1 decision models (LiquidAI/d1-2B, LiquidAI/d1-Omni-2B).

Named questions over a state in, typed answers out, in one forward pass. The request and response follow the Liquid
API's `POST /decisions/v1/systemone` and the llama.cpp server's `POST /v1/systemone`: `state`, `questions`, `images`
and `audio` as data URLs or `{content_type, base64}` objects, llama.cpp's `files`, a spoken question's
`{"type": "input_audio", ...}` instructions. OpenArc adds `videos` and the open-weight models' call options
(`OV_SystemOneConfig`), and a batch of requests in one call.
"""

from __future__ import annotations

import math
from enum import Enum
from typing import Annotated, Any, Dict, List, Literal, Optional, Union

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# --------------------------------------------------------------------------- #
# options: per request, or a model's defaults (config.yaml `system_one_config`)
# --------------------------------------------------------------------------- #

class ScoreReadout(str, Enum):
    """How a score question's level distribution becomes its answer."""

    MEDIAN = "median"  # the first level whose cumulative probability reaches one half (optimal for absolute error)
    MEAN = "mean"  # the expected level, unrounded
    ARGMAX = "argmax"  # the likeliest level


class OV_SystemOneConfig(BaseModel):
    """How a call reads its answers. Every field is a model default in config.yaml or a request option."""

    score_readout: ScoreReadout = Field(
        default=ScoreReadout.MEDIAN,
        description="A score's answer: the median level (default), the expected level (`mean`), or the likeliest.")
    abstain_below: Optional[float] = Field(
        default=None, gt=0, le=1,
        description="A choice with an \"I don't know\" option picks it when the best other option holds less than "
                    "this share of the other options' probability. Off by default.")
    set_size: Optional[int] = Field(
        default=None, ge=1,
        description="Questions read together after the state in one pass (the model's trained size, 16, by "
                    "default). Larger is faster and costs some accuracy on text.")


# --------------------------------------------------------------------------- #
# media
# --------------------------------------------------------------------------- #


class EncodedMedia(BaseModel):
    """A file as its content type and Base64 contents: the object form of a data URL."""

    model_config = ConfigDict(extra="forbid")
    content_type: str = Field(description="The media type, e.g. image/png, audio/wav, video/mp4.")
    base64: str


def _data_url(value: str) -> str:
    if not value.startswith("data:") or ";base64," not in value:
        raise ValueError("a media item is a Base64 data URL (data:<type>;base64,...) or {content_type, base64}; "
                         "remote URLs and paths are not accepted")
    return value


DataUrl = Annotated[str, Field(description="data:<content type>;base64,<contents>")]
MediaInput = Union[DataUrl, EncodedMedia]


def _check_media(items: Any) -> Any:
    """Every string item of a media list is a data URL."""
    if isinstance(items, list):
        return [_data_url(x) if isinstance(x, str) else x for x in items]
    return items


class VideoFrames(BaseModel):
    """A video as its decoded frames, in order, and the rate they were taken at."""

    model_config = ConfigDict(extra="forbid")
    frames: List[MediaInput] = Field(min_length=1, description="The frames as pictures.")
    fps: float = Field(gt=0, description="Frames per second of `frames`: the prompt carries their timestamps.")

    @field_validator("frames", mode="before")
    @classmethod
    def _frames(cls, v):
        return _check_media(v)


VideoInput = Union[DataUrl, EncodedMedia, VideoFrames]


class InputAudio(BaseModel):
    model_config = ConfigDict(extra="forbid")
    data: str = Field(description="The clip, Base64 (a data URL is accepted too).")
    format: str = Field(default="wav", description="wav, mp3, flac or ogg.")


class SpokenInstructions(BaseModel):
    """A spoken question: its instructions are a clip (d1-Omni only)."""

    model_config = ConfigDict(extra="forbid")
    type: Literal["input_audio"]
    input_audio: InputAudio


# --------------------------------------------------------------------------- #
# questions
# --------------------------------------------------------------------------- #


class _Question(BaseModel):
    model_config = ConfigDict(extra="forbid")
    instructions: Union[str, SpokenInstructions] = Field(description="The question, written or spoken.")

    @field_validator("instructions")
    @classmethod
    def _not_blank(cls, v):
        if isinstance(v, str) and not v.strip():
            raise ValueError('"instructions" is the question as text, or a spoken one')
        return v


class NoulCriteria(BaseModel):
    model_config = ConfigDict(extra="forbid", populate_by_name=True)
    yes: Optional[str] = Field(default=None, alias="true", description="What yes means.")
    no: Optional[str] = Field(default=None, alias="false", description="What no means.")


class NoulQuestion(_Question):
    """Yes or no: answers P(yes)."""

    type: Literal["noul"]
    criteria: Optional[NoulCriteria] = None


class ChoiceQuestion(_Question):
    """One of the options `criteria` names ({name: description}), or with `multiple` any of them."""

    type: Literal["choice"]
    criteria: Dict[str, Optional[str]] = Field(min_length=1)
    multiple: bool = False


class ScoreQuestion(_Question):
    """One of 2 to 10 ordered levels, lowest first."""

    type: Literal["score"]
    criteria: List[str] = Field(min_length=2, max_length=10)


class ReadQuestion(_Question):
    """A text or a date read from the state, with its span."""

    type: Literal["text", "date"]


class NumberQuestion(_Question):
    """A number read from the state; with `range`, an estimate on at most 128 values from low to high."""

    type: Literal["number"]
    unit: Optional[str] = None
    range: Optional[List[float]] = Field(default=None, min_length=2, max_length=2)
    step: Optional[float] = Field(default=None, gt=0)

    @model_validator(mode="after")
    def _estimate(self):
        if self.step is not None and self.range is None:
            raise ValueError('"step" needs a "range": {"type": "number", "range": [0, 10], "step": 1}')
        if self.range is not None:
            low, high = self.range
            if not low < high:
                raise ValueError(f"an estimate's range runs low to high, not {self.range}")
            if self.step is not None and not math.isclose((high - low) / self.step, round((high - low) / self.step)):
                raise ValueError(f"an estimate's step divides its range: not {self.range} in steps of {self.step}")
        return self

    @property
    def estimate(self) -> bool:
        return self.range is not None


class BoxQuestion(_Question):
    """Where one object is in the one picture."""

    type: Literal["box"]


class BoxesQuestion(_Question):
    """Every instance of something in the one picture: `max` reads at most that many (16 by default)."""

    type: Literal["boxes"]
    max: Optional[int] = Field(default=None, ge=1)


Question = Annotated[
    Union[NoulQuestion, ChoiceQuestion, ScoreQuestion, ReadQuestion, NumberQuestion, BoxQuestion, BoxesQuestion],
    Field(discriminator="type"),
]


# --------------------------------------------------------------------------- #
# requests
# --------------------------------------------------------------------------- #


class SystemOneInput(BaseModel):
    """One state, its media and its named questions."""

    model_config = ConfigDict(extra="forbid")
    state: Any = Field(default=None, description="A string, any JSON value, or null when the media are the state.")
    questions: Dict[str, Question] = Field(min_length=1)
    images: List[MediaInput] = Field(default_factory=list, description="Pictures (JPEG, PNG, WebP).")
    audio: List[MediaInput] = Field(default_factory=list, description="Clips (WAV, MP3, FLAC, OGG); d1-Omni only.")
    videos: List[VideoInput] = Field(default_factory=list,
                                     description="Videos: a file (decoded with ffmpeg) or its frames with their fps.")
    files: List[MediaInput] = Field(default_factory=list,
                                    description="llama.cpp's media list: images, audio or video by content type.")

    @field_validator("images", "audio", "files", "videos", mode="before")
    @classmethod
    def _media(cls, v):
        return _check_media(v)


class SystemOneRequest(SystemOneInput, OV_SystemOneConfig):
    """`POST /v1/systemone`: one request, its call options unset by default (the model's config applies)."""

    model: str


class SystemOneBatchRequest(OV_SystemOneConfig):
    """`POST /v1/systemone/batch`: many requests in one call, read in shared passes."""

    model_config = ConfigDict(extra="forbid")
    model: str
    requests: List[SystemOneInput] = Field(min_length=1)


# --------------------------------------------------------------------------- #
# answers
# --------------------------------------------------------------------------- #


class _Answer(BaseModel):
    model_config = ConfigDict(extra="forbid")


class NoulAnswer(_Answer):
    type: Literal["noul"]
    noul: float


class ChoiceAnswer(_Answer):
    type: Literal["choice"]
    choice: str
    confidence: float
    probabilities: Dict[str, float]


class MultipleChoiceAnswer(_Answer):
    type: Literal["choice"]
    choices: List[str] = Field(description="The options with P(yes) of at least 0.5.")
    probabilities: Dict[str, float] = Field(description="Each option's own P(yes).")


class ScoreAnswer(_Answer):
    type: Literal["score"]
    score: float
    confidence: float
    probabilities: Dict[str, float]
    legend: Dict[str, str]


class ReadAnswer(_Answer):
    """A value read from the state, None (with its span and text) when `found` is under 0.5."""

    type: Literal["text", "number", "date"]
    text: Optional[str] = None
    number: Optional[Union[int, float]] = None
    date: Optional[str] = None
    unit: Optional[str] = None
    span: Optional[List[int]] = None
    found: float
    path: Optional[str] = Field(default=None, description="The JSON Pointer of the string read, in a JSON state.")


class EstimateAnswer(_Answer):
    type: Literal["number"]
    number: float = Field(description="The median.")
    interval: List[float] = Field(description="The 10th and 90th percentiles.")
    unit: Optional[str] = None


class BoxCoords(BaseModel):
    """Edges as fractions of the picture: top and bottom from its top, left and right from its left."""

    top: float
    bottom: float
    left: float
    right: float


class BoxAnswer(_Answer):
    type: Literal["box"]
    box: Optional[BoxCoords]
    found: float
    confidence: float


class FoundBox(_Answer):
    box: BoxCoords
    found: float
    confidence: float


class BoxesAnswer(_Answer):
    type: Literal["boxes"]
    boxes: List[FoundBox]
    count: int
    at_least: bool = Field(description="Every instance read was present: the picture may hold more.")
    presence: List[float] = Field(description="P(count >= k) for each instance read.")


Answer = Union[NoulAnswer, ChoiceAnswer, MultipleChoiceAnswer, ScoreAnswer, ReadAnswer, EstimateAnswer, BoxAnswer,
               BoxesAnswer]


class SystemOneUsage(BaseModel):
    input_tokens: int
    output_tokens: int = 0


class SystemOneResult(BaseModel):
    answers: Dict[str, Answer]
    usage: SystemOneUsage


class SystemOneResponse(SystemOneResult):
    model: str


class SystemOneBatchResponse(BaseModel):
    model: str
    responses: List[SystemOneResult]
