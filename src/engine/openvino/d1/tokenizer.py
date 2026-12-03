"""The checkpoint's tokenizer for building d1 prompts: `tokenizer.json` through the `tokenizers` library."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

from tokenizers import Tokenizer

# A zero-width space after the first character of a special token's string in the caller's text: it reads the same
# and is no longer the token, so a state holding `<|im_end|>` cannot close its turn.
BREAK = "​"
# texts up to this long are memoised: question suffixes, headers and option codes repeat, states and prompts rarely
CACHED_CHARS = 512


class D1Tokenizer:
    """Encoding without added special tokens, with character offsets, and the caller's text kept plain."""

    def __init__(self, tokenizer: Tokenizer, bos_token: str = ""):
        self._tok = tokenizer
        self.bos_token = bos_token
        specials = sorted((t.content for t in tokenizer.get_added_tokens_decoder().values()
                           if t.special and len(t.content) > 1 and BREAK not in t.content), key=len, reverse=True)
        self._specials = re.compile("|".join(map(re.escape, specials))) if specials else None
        self._cached = lru_cache(maxsize=8192)(self._encode)

    @classmethod
    def from_dir(cls, path: str | Path) -> "D1Tokenizer":
        path = Path(path)
        config = json.loads((path / "tokenizer_config.json").read_text()) if (path / "tokenizer_config.json").exists() else {}
        bos = config.get("bos_token")
        bos = bos.get("content") if isinstance(bos, dict) else bos
        return cls(Tokenizer.from_file(str(path / "tokenizer.json")), bos if isinstance(bos, str) else "")

    def encode(self, text: str) -> tuple[int, ...]:
        """`text`'s ids, without special tokens added."""
        return self._cached(text) if len(text) <= CACHED_CHARS else self._encode(text)

    def _encode(self, text: str) -> tuple[int, ...]:
        return tuple(self._tok.encode(text, add_special_tokens=False).ids)

    def encode_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Ids and each token's (start, end) character offsets."""
        enc = self._tok.encode(text, add_special_tokens=False)
        return enc.ids, enc.offsets

    def decode(self, ids) -> str:
        return self._tok.decode(list(ids), skip_special_tokens=False)

    def token_id(self, token: str) -> int | None:
        return self._tok.token_to_id(token)

    def single(self, text: str) -> int | None:
        """The one token `text` encodes to, or None when it takes more or fewer."""
        ids = self.encode(text)
        return ids[0] if len(ids) == 1 else None

    def plain(self, text: str) -> str:
        """`text` with no special token left in it once encoded (unchanged when it holds none)."""
        return self.plain_offsets(text, offsets=False)[0]

    def plain_offsets(self, text: str, offsets: bool = True) -> tuple[str, list[int] | None]:
        """`plain(text)`, and every character boundary of it mapped to one of `text`."""
        boundaries = list(range(len(text) + 1)) if offsets else None
        if self._specials is None:
            return text, boundaries
        found = 1
        while found:  # again for a match that overlapped the one broken before it
            if offsets:
                for at in reversed([m.start() + 1 for m in self._specials.finditer(text)]):
                    boundaries.insert(at, boundaries[at])
            text, found = self._specials.subn(lambda m: m[0][0] + BREAK + m[0][1:], text)
        return text, boundaries
