"""Per-architecture token-id enums.

Every supported architecture has one ``Vocab`` enum: the literal ids of the tokens OpenArc slices sequences at
(media placeholders, reasoning / tool-call / channel / header boundaries, the newline tokens templates frame them
with). Pre- and post-processing compare ids against these members and never look at text to decide anything.

Each member also records the text its id must decode to. That text is used once, when a checkpoint loads:
``verify`` refuses a tokenizer whose ids differ (another vocabulary would be mis-sliced silently), and the media
ids a ``config.json`` declares must agree too. The input side also writes the member's text when it expands a media
placeholder in the rendered prompt, which the tokenizer then encodes back to the same id.

Shared code reaches members by name (``vocab.get("THINK_OPEN")``); an architecture without that token simply has
no such member.
"""

from __future__ import annotations

from enum import IntEnum
from typing import Any, Dict, Iterable, List, Mapping, Optional, Type

from src.engine.openvino.vlm.text.tokenizer import Tokenizer


class VocabularyError(ValueError):
    pass


class Vocab(IntEnum):
    """Base of the per-architecture enums: ``MEMBER = id, "decoded text"``."""

    def __new__(cls, token_id: int, text: str):
        member = int.__new__(cls, token_id)
        member._value_ = token_id
        member.text = text
        return member

    @classmethod
    def of(cls, token_id: int) -> Optional["Vocab"]:
        """The member with this id, or ``None`` for any other token."""
        return cls._value2member_map_.get(int(token_id))

    @classmethod
    def get(cls, name: str) -> Optional["Vocab"]:
        return cls.__members__.get(name)

    @classmethod
    def ids(cls, names: Iterable[str]) -> List[int]:
        """Ids of the members among ``names`` this architecture has."""
        return [int(m) for m in (cls.get(n) for n in names) if m is not None]

    @classmethod
    def verify(cls, tokenizer: Tokenizer, config: Optional[Mapping[str, Any]] = None) -> None:
        """Refuse a checkpoint whose tokenizer (or ``config.json`` media ids) disagrees with this enum."""
        wrong = []
        for member in cls:
            decoded = tokenizer.decode([int(member)], skip_special_tokens=False)
            if decoded != member.text:
                wrong.append(f"{member.name}={int(member)} decodes to {decoded!r}, expected {member.text!r}")
        for key, value in _config_ids(config or {}).items():
            member = cls.get(CONFIG_KEYS[key])
            if member is not None and value != int(member):
                wrong.append(f"config {key}={value}, {cls.__name__}.{member.name}={int(member)}")
        if wrong:
            raise VocabularyError(f"The checkpoint's vocabulary is not {cls.__name__}: " + "; ".join(wrong))


#: ``config.json`` keys that name a media token's id, and the member they must match.
CONFIG_KEYS: Dict[str, str] = {
    "image_token_id": "IMAGE_PAD",
    "video_token_id": "VIDEO_PAD",
    "audio_token_id": "AUDIO_PAD",
    "vision_start_token_id": "VISION_START",
    "vision_end_token_id": "VISION_END",
    "boi_token_id": "IMAGE_START",
    "eoi_token_id": "IMAGE_END",
    "image_start_id": "IMAGE_START",
    "image_end_id": "IMAGE_END",
    "slice_start_id": "SLICE_START",
    "slice_end_id": "SLICE_END",
}


def _config_ids(config: Mapping[str, Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for section in (config, config.get("text_config") or {}, config.get("llm_config") or {}):
        for key in CONFIG_KEYS:
            value = section.get(key)
            if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
                out.setdefault(key, value)
    return out


# ================================================================================================ Qwen
class Qwen3VLVocab(Vocab):
    """Qwen3-VL (Qwen3 vocabulary)."""

    NEWLINE = 198, "\n"
    DOUBLE_NEWLINE = 271, "\n\n"
    END_OF_TEXT = 151643, "<|endoftext|>"
    TURN_START = 151644, "<|im_start|>"
    TURN_END = 151645, "<|im_end|>"
    VISION_START = 151652, "<|vision_start|>"
    VISION_END = 151653, "<|vision_end|>"
    IMAGE_PAD = 151655, "<|image_pad|>"
    VIDEO_PAD = 151656, "<|video_pad|>"
    TOOL_CALL_OPEN = 151657, "<tool_call>"
    TOOL_CALL_CLOSE = 151658, "</tool_call>"
    THINK_OPEN = 151667, "<think>"
    THINK_CLOSE = 151668, "</think>"


class Qwen35Vocab(Vocab):
    """Qwen3.5 / Qwen4 (dense, MoE, experimental): the 248k vocabulary."""

    NEWLINE = 198, "\n"
    DOUBLE_NEWLINE = 271, "\n\n"
    END_OF_TEXT = 248044, "<|endoftext|>"
    TURN_START = 248045, "<|im_start|>"
    TURN_END = 248046, "<|im_end|>"
    VISION_START = 248053, "<|vision_start|>"
    VISION_END = 248054, "<|vision_end|>"
    IMAGE_PAD = 248056, "<|image_pad|>"
    VIDEO_PAD = 248057, "<|video_pad|>"
    TOOL_CALL_OPEN = 248058, "<tool_call>"
    TOOL_CALL_CLOSE = 248059, "</tool_call>"
    THINK_OPEN = 248068, "<think>"
    THINK_CLOSE = 248069, "</think>"


# ================================================================================================ MiniCPM
class MiniCPMV26Vocab(Vocab):
    """MiniCPM-V 2.6 (Qwen2 vocabulary, no reasoning or tool tokens)."""

    NEWLINE = 198, "\n"
    DOUBLE_NEWLINE = 271, "\n\n"
    UNK = 128244, "<unk>"
    END_OF_TEXT = 151643, "<|endoftext|>"
    TURN_START = 151644, "<|im_start|>"
    TURN_END = 151645, "<|im_end|>"
    IMAGE_START = 151646, "<image>"
    IMAGE_END = 151647, "</image>"
    SLICE_START = 151656, "<slice>"
    SLICE_END = 151657, "</slice>"
    IMAGE_ID_START = 151658, "<image_id>"
    IMAGE_ID_END = 151659, "</image_id>"


class MiniCPMO26Vocab(Vocab):
    """MiniCPM-o 2.6 (Qwen2.5 vocabulary with tool-call tokens)."""

    NEWLINE = 198, "\n"
    DOUBLE_NEWLINE = 271, "\n\n"
    UNK = 128244, "<unk>"
    END_OF_TEXT = 151643, "<|endoftext|>"
    TURN_START = 151644, "<|im_start|>"
    TURN_END = 151645, "<|im_end|>"
    TOOL_CALL_OPEN = 151657, "<tool_call>"
    TOOL_CALL_CLOSE = 151658, "</tool_call>"
    IMAGE_START = 151665, "<image>"
    IMAGE_END = 151666, "</image>"
    SLICE_START = 151675, "<slice>"
    SLICE_END = 151676, "</slice>"
    IMAGE_ID_START = 151677, "<image_id>"
    IMAGE_ID_END = 151678, "</image_id>"


class MiniCPMV45Vocab(Vocab):
    """MiniCPM-V 4.5 (Qwen3 vocabulary)."""

    NEWLINE = 198, "\n"
    DOUBLE_NEWLINE = 271, "\n\n"
    UNK = 128244, "<unk>"
    END_OF_TEXT = 151643, "<|endoftext|>"
    TURN_START = 151644, "<|im_start|>"
    TURN_END = 151645, "<|im_end|>"
    TOOL_CALL_OPEN = 151657, "<tool_call>"
    TOOL_CALL_CLOSE = 151658, "</tool_call>"
    THINK_OPEN = 151667, "<think>"
    THINK_CLOSE = 151668, "</think>"
    IMAGE_START = 151669, "<image>"
    IMAGE_END = 151670, "</image>"
    SLICE_START = 151679, "<slice>"
    SLICE_END = 151680, "</slice>"
    IMAGE_ID_START = 151681, "<image_id>"
    IMAGE_ID_END = 151682, "</image_id>"


class MiniCPMV46Vocab(Vocab):
    """MiniCPM-V 4.6 / MiniCPM-OCR / MiniCPM-V 4.7 (the Qwen3.5 vocabulary plus MiniCPM's image markers)."""

    NEWLINE = 198, "\n"
    DOUBLE_NEWLINE = 271, "\n\n"
    END_OF_TEXT = 248044, "<|endoftext|>"
    TURN_START = 248045, "<|im_start|>"
    TURN_END = 248046, "<|im_end|>"
    IMAGE_PAD = 248056, "<|image_pad|>"
    VIDEO_PAD = 248057, "<|video_pad|>"
    TOOL_CALL_OPEN = 248058, "<tool_call>"
    TOOL_CALL_CLOSE = 248059, "</tool_call>"
    THINK_OPEN = 248068, "<think>"
    THINK_CLOSE = 248069, "</think>"
    UNK = 248077, "<unk>"
    IMAGE_START = 248078, "<image>"
    IMAGE_END = 248079, "</image>"
    SLICE_START = 248088, "<slice>"
    SLICE_END = 248089, "</slice>"
    IMAGE_ID_START = 248090, "<image_id>"
    IMAGE_ID_END = 248091, "</image_id>"


# ================================================================================================ Gemma 4
class Gemma4Vocab(Vocab):
    PAD = 0, "<pad>"
    EOS = 1, "<eos>"
    BOS = 2, "<bos>"
    TOOL_CALL_OPEN = 48, "<|tool_call>"
    TOOL_CALL_CLOSE = 49, "<tool_call|>"
    TOOL_RESPONSE_OPEN = 50, "<|tool_response>"
    STRING_DELIMITER = 52, '<|"|>'
    CHANNEL_OPEN = 100, "<|channel>"
    CHANNEL_CLOSE = 101, "<channel|>"
    TURN_START = 105, "<|turn>"
    TURN_END = 106, "<turn|>"
    NEWLINE = 107, "\n"
    DOUBLE_NEWLINE = 108, "\n\n"
    IMAGE_START = 255999, "<|image>"
    IMAGE_PAD = 258880, "<|image|>"
    AUDIO_PAD = 258881, "<|audio|>"
    IMAGE_END = 258882, "<image|>"
    VIDEO_PAD = 258884, "<|video|>"


# ================================================================================================ Muse Glimmer
class MuseGlimmerVocab(Vocab):
    NEWLINE = 198, "\n"
    TO = 328, " to"
    DOUBLE_NEWLINE = 368, "\n\n"
    TO_SELF = 19669, "=self"
    TO_USER = 76976, "=user"
    ASSISTANT = 140680, "assistant"
    BOS = 200000, "<|begin_of_text|>"
    EOS = 200001, "<|end_of_text|>"
    MESSAGE_END = 200007, "<|eom|>"
    TURN_END = 200008, "<|eot|>"
    HEADER_START = 200022, "<|start|>"
    HEADER_END = 200023, "<|message|>"
    IMAGE_START = 200080, "<|image_start|>"
    IMAGE_END = 200081, "<|image_end|>"
    VIDEO_START = 200082, "<|vid_start|>"
    VIDEO_END = 200083, "<|vid_end|>"
    FRAME_SEPARATOR = 200087, "<|vid_frame_separator|>"
    VIDEO_PAD = 200091, "<|video|>"
    IMAGE_PAD = 200092, "<|patch|>"


# ================================================================================================ LFM3
class LFM3Vocab(Vocab):
    """LFM3-VL."""

    DOUBLE_NEWLINE = 8, "\n\n"
    NEWLINE = 207, "\n"
    PAD = 124893, "<|pad|>"
    BOS = 124894, "<|startoftext|>"
    TURN_START = 124899, "<|im_start|>"
    TURN_END = 124900, "<|im_end|>"
    THINK_OPEN = 124901, "<think>"
    THINK_CLOSE = 124902, "</think>"
    VISION_START = 125009, "<|vision_start|>"
    VISION_END = 125010, "<|vision_end|>"
    TOOL_CALL_OPEN = 125019, "<tool_call>"
    TOOL_CALL_CLOSE = 125020, "</tool_call>"
    VIDEO_PAD = 125029, "<|video|>"
    IMAGE_PAD = 125030, "<|image|>"


class LFM3OmniVocab(Vocab):
    """LFM3-Omni: LFM3-VL's vocabulary plus audio."""

    DOUBLE_NEWLINE = 8, "\n\n"
    NEWLINE = 207, "\n"
    PAD = 124893, "<|pad|>"
    BOS = 124894, "<|startoftext|>"
    TURN_START = 124899, "<|im_start|>"
    TURN_END = 124900, "<|im_end|>"
    THINK_OPEN = 124901, "<think>"
    THINK_CLOSE = 124902, "</think>"
    VISION_START = 125009, "<|vision_start|>"
    VISION_END = 125010, "<|vision_end|>"
    TOOL_CALL_OPEN = 125019, "<tool_call>"
    TOOL_CALL_CLOSE = 125020, "</tool_call>"
    VIDEO_PAD = 125029, "<|video|>"
    IMAGE_PAD = 125030, "<|image|>"
    AUDIO_PAD = 125031, "<|audio|>"


# ================================================================================================ registry
VOCABS: Dict[str, Type[Vocab]] = {
    "qwen3_vl": Qwen3VLVocab,
    **dict.fromkeys(("qwen3_5", "qwen3_5_moe", "qwen4", "qwen4_exp", "qwen4_moe"), Qwen35Vocab),
    **dict.fromkeys(("gemma4", "gemma4_unified"), Gemma4Vocab),
    "muse_glimmer": MuseGlimmerVocab,
    "lfm3_vl": LFM3Vocab,
    "lfm3_omni": LFM3OmniVocab,
    "minicpmo": MiniCPMO26Vocab,
    **dict.fromkeys(("minicpmv4_6", "minicpm_ocr", "minicpmv4_7"), MiniCPMV46Vocab),
}
#: ``model_type`` "minicpmv" covers several releases; ``config.json`` "version" tells them apart.
MINICPMV_VERSIONS: Dict[float, Type[Vocab]] = {2.6: MiniCPMV26Vocab, 4.5: MiniCPMV45Vocab}


def vocab_for(config: Mapping[str, Any]) -> Type[Vocab]:
    model_type = config.get("model_type")
    if model_type == "minicpmv":
        version = float(config.get("version") or 2.6)
        if version not in MINICPMV_VERSIONS:
            raise VocabularyError(f"MiniCPM-V {version} is not supported; supported: {sorted(MINICPMV_VERSIONS)}")
        return MINICPMV_VERSIONS[version]
    if model_type not in VOCABS:
        raise VocabularyError(f"No token vocabulary for model_type {model_type!r}")
    return VOCABS[model_type]


def load_vocab(tokenizer: Tokenizer, config: Mapping[str, Any]) -> Type[Vocab]:
    """The checkpoint's enum, verified against its tokenizer and config."""
    vocab = vocab_for(config)
    vocab.verify(tokenizer, config)
    return vocab
