"""Tokenizer for the VLM runtime, on the Hugging Face ``tokenizers`` library alone (no transformers).

Reads ``tokenizer.json`` for the vocabulary and pipeline and ``tokenizer_config.json`` (plus a legacy
``special_tokens_map.json``) for the named special tokens chat templates see (``bos_token``, ``eos_token``...).
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Union

import numpy as np
from tokenizers import Tokenizer as _HFTokenizer

# The named special tokens transformers hands to chat templates (``PreTrainedTokenizerBase.SPECIAL_TOKENS_ATTRIBUTES``).
SPECIAL_TOKEN_NAMES = ("bos_token", "eos_token", "unk_token", "sep_token", "pad_token", "cls_token", "mask_token")


def _read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}


def _token_content(value) -> Optional[str]:
    if isinstance(value, dict):
        value = value.get("content")
    return value if isinstance(value, str) else None


@dataclass(frozen=True)
class AddedToken:
    id: int
    content: str
    special: bool


class Tokenizer:
    def __init__(self, tokenizer: _HFTokenizer, config: Optional[dict] = None, added: Optional[Dict[str, AddedToken]] = None):
        self._tok = tokenizer
        self.config = dict(config or {})
        self.added_tokens: Dict[str, AddedToken] = dict(added or {})
        self.special_tokens_map: Dict[str, str] = {}
        for name in SPECIAL_TOKEN_NAMES:
            content = _token_content(self.config.get(name))
            if content is not None:
                self.special_tokens_map[name] = content
        self._newline_ids: Optional[List[int]] = None

    @classmethod
    def from_model_dir(cls, model_dir: Union[str, Path]) -> "Tokenizer":
        model_dir = Path(model_dir)
        path = model_dir / "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError(f"{model_dir} has no tokenizer.json")
        raw = json.loads(path.read_text(encoding="utf-8"))
        config = _read_json(model_dir / "tokenizer_config.json")
        for key, value in _read_json(model_dir / "special_tokens_map.json").items():
            config.setdefault(key, value)
        added: Dict[str, AddedToken] = {}
        for entry in raw.get("added_tokens", []):
            added[entry["content"]] = AddedToken(int(entry["id"]), entry["content"], bool(entry.get("special", False)))
        for index, entry in (config.get("added_tokens_decoder") or {}).items():
            content = entry.get("content")
            if content is not None:
                added[content] = AddedToken(int(index), content, bool(entry.get("special", added.get(content, AddedToken(0, "", False)).special)))
        return cls(_HFTokenizer.from_str(json.dumps(raw)), config, added)

    # ---------------------------------------------------------------------------------------------- ids
    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size(with_added_tokens=True)

    def token_to_id(self, token: str) -> Optional[int]:
        return self._tok.token_to_id(token)

    def id_to_token(self, token_id: int) -> Optional[str]:
        return self._tok.id_to_token(int(token_id))

    def special_id(self, name: str) -> Optional[int]:
        """Id of a named special token (``bos_token`` ...), if the tokenizer defines it."""
        content = self.special_tokens_map.get(name)
        return None if content is None else self.token_to_id(content)

    # ---------------------------------------------------------------------------------------------- encode
    def encode(self, text: str, add_special_tokens: bool = False) -> List[int]:
        """Normal encoding: added tokens in ``text`` are matched."""
        return list(self._tok.encode(text, add_special_tokens=add_special_tokens).ids)

    def encode_plain(self, text: str) -> List[int]:
        """``text`` as plain text: no added token, special or not, can be matched (transformers'
        ``_encode_without_added_tokens``)."""
        if self._tok.normalizer is not None:
            text = self._tok.normalizer.normalize_str(text)
        splits = [text]
        if self._tok.pre_tokenizer is not None:
            splits = [piece for piece, _ in self._tok.pre_tokenizer.pre_tokenize_str(text)]
        return [token.id for piece in splits for token in self._tok.model.tokenize(piece)]

    def encode_piece(self, text: str, plain: bool) -> List[int]:
        """Encode a piece from the middle of a sequence. SentencePiece-style tokenizers add a prefix space at the
        start of a string, so the piece is encoded after a newline that is then removed (as transformers does)."""
        encode = self.encode_plain if plain else self.encode
        if self._newline_ids is None:
            self._newline_ids = self.encode("\n")
        ids = encode("\n" + text)
        if ids[: len(self._newline_ids)] == self._newline_ids:
            return ids[len(self._newline_ids) :]
        return encode(text)

    def adds_special_tokens(self) -> bool:
        processor = self._tok.post_processor
        return processor is not None and processor.num_special_tokens_to_add(False) > 0

    # ---------------------------------------------------------------------------------------------- decode
    def decode(self, ids: Union[int, Iterable[int]], skip_special_tokens: bool = True) -> str:
        if isinstance(ids, (int, np.integer)):
            ids = [int(ids)]
        return self._tok.decode([int(i) for i in ids], skip_special_tokens=skip_special_tokens)

    def batch_decode(self, sequences: Sequence[Sequence[int]], skip_special_tokens: bool = True) -> List[str]:
        return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in sequences]
