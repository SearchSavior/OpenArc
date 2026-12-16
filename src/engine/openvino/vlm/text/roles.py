"""Token roles: the stable single-token checkpoints of a model's sequences, named by what they do.

Every architecture registers the special tokens it relies on by role (``IMAGE_PAD``, ``THINK_OPEN``, ...). The table
is resolved once against ``tokenizer.json``: each token must be one token of the vocabulary and must encode to
exactly that id, so a role is always a single id and slicing a sequence at roles never needs text search.

Input side, the preprocessors use roles to find media slots in the token ids they built; output side, the parsers
use them to cut generated ids into reasoning / content / tool-call buckets.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple, Union

from src.engine.openvino.vlm.text.tokenizer import Tokenizer


class TokenRole(str, Enum):
    # ---- media (input)
    IMAGE_PAD = "image_pad"
    VIDEO_PAD = "video_pad"
    VISION_START = "vision_start"
    VISION_END = "vision_end"
    IMAGE_START = "image_start"
    IMAGE_END = "image_end"
    VIDEO_START = "video_start"
    VIDEO_END = "video_end"
    FRAME_SEPARATOR = "frame_separator"
    SLICE_START = "slice_start"
    SLICE_END = "slice_end"
    IMAGE_ID_START = "image_id_start"
    IMAGE_ID_END = "image_id_end"
    UNK = "unk"
    # ---- turns
    TURN_START = "turn_start"
    TURN_END = "turn_end"
    EOS = "eos"
    # ---- generation (output)
    THINK_OPEN = "think_open"
    THINK_CLOSE = "think_close"
    TOOL_CALL_OPEN = "tool_call_open"
    TOOL_CALL_CLOSE = "tool_call_close"
    TOOL_RESPONSE_OPEN = "tool_response_open"
    TOOL_RESPONSE_CLOSE = "tool_response_close"
    CHANNEL_OPEN = "channel_open"
    CHANNEL_CLOSE = "channel_close"
    STRING_DELIMITER = "string_delimiter"
    #: Header-routed messages (``<|start|>{author} to={recipient}<|message|>{body}<|eom|>``).
    HEADER_START = "header_start"
    HEADER_END = "header_end"
    MESSAGE_END = "message_end"


class RoleError(ValueError):
    pass


@dataclass(frozen=True)
class RoleSpec:
    """``role`` is held by the first of ``tokens`` the tokenizer has as a single token."""

    role: TokenRole
    tokens: Tuple[str, ...]
    required: bool = True

    @classmethod
    def of(cls, role: TokenRole, tokens: Union[str, Sequence[str]], required: bool = True) -> "RoleSpec":
        return cls(role, (tokens,) if isinstance(tokens, str) else tuple(tokens), required)


def single_token_id(tokenizer: Tokenizer, token: str) -> Optional[int]:
    """The id of ``token`` if it is one token that also encodes to itself, else ``None``."""
    token_id = tokenizer.token_to_id(token)
    if token_id is None:
        return None
    return token_id if tokenizer.encode(token) == [token_id] else None


class RoleTable:
    def __init__(self, ids: Mapping[TokenRole, int], tokens: Mapping[TokenRole, str]):
        self._ids: Dict[TokenRole, int] = dict(ids)
        self._tokens: Dict[TokenRole, str] = dict(tokens)
        self._roles: Dict[int, TokenRole] = {}
        for role, token_id in self._ids.items():
            self._roles.setdefault(token_id, role)

    @classmethod
    def resolve(cls, tokenizer: Tokenizer, specs: Iterable[RoleSpec], overrides: Optional[Mapping[TokenRole, int]] = None) -> "RoleTable":
        """Resolve ``specs`` against ``tokenizer``. ``overrides`` pins ids given by ``config.json`` (they win over the
        spec's token strings, but must still be single tokens of the vocabulary)."""
        ids: Dict[TokenRole, int] = {}
        tokens: Dict[TokenRole, str] = {}
        overrides = dict(overrides or {})
        for spec in specs:
            pinned = overrides.pop(spec.role, None)
            if pinned is not None and int(pinned) >= 0:
                token = tokenizer.id_to_token(int(pinned))
                if token is None or single_token_id(tokenizer, token) != int(pinned):
                    raise RoleError(f"config pins {spec.role.value} to id {pinned}, which is not a single token")
                ids[spec.role], tokens[spec.role] = int(pinned), token
                continue
            for token in spec.tokens:
                token_id = single_token_id(tokenizer, token)
                if token_id is not None:
                    ids[spec.role], tokens[spec.role] = token_id, token
                    break
            else:
                if spec.required:
                    raise RoleError(f"The tokenizer has none of {list(spec.tokens)} as a single token for {spec.role.value}")
        return cls(ids, tokens)

    def __contains__(self, role: TokenRole) -> bool:
        return role in self._ids

    def id(self, role: TokenRole) -> int:
        try:
            return self._ids[role]
        except KeyError:
            raise RoleError(f"This model has no {role.value} token") from None

    def get(self, role: TokenRole) -> Optional[int]:
        return self._ids.get(role)

    def token(self, role: TokenRole) -> str:
        try:
            return self._tokens[role]
        except KeyError:
            raise RoleError(f"This model has no {role.value} token") from None

    def role_of(self, token_id: int) -> Optional[TokenRole]:
        return self._roles.get(int(token_id))

    def items(self):
        return self._ids.items()
