"""Incremental detokenization of one output segment (a reasoning block, a content run...).

``IncrementalDecoder`` turns token ids into text deltas without re-decoding the whole segment each step: it decodes
from the previous token on (so word-initial spaces survive Metaspace / byte-level decoders) and holds a delta back
while it ends in an incomplete UTF-8 sequence (``U+FFFD``).

``TextStream`` adds the trimming a bucket wants: leading whitespace dropped, trailing whitespace held until more text
follows it (and dropped if the segment ends first), and optionally the segment's first line (a channel name).
"""

from __future__ import annotations

from typing import List

from src.engine.openvino.vlm.text.tokenizer import Tokenizer

REPLACEMENT = "\ufffd"


class IncrementalDecoder:
    def __init__(self, tokenizer: Tokenizer, skip_special_tokens: bool = True):
        self.tokenizer = tokenizer
        self.skip_special_tokens = skip_special_tokens
        self.ids: List[int] = []
        self.prefix = 0  # first id of the decode window
        self.read = 0  # ids before this one have been emitted

    def _decode(self, ids: List[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=self.skip_special_tokens) if ids else ""

    def push(self, token_id: int) -> str:
        self.ids.append(int(token_id))
        prefix_text = self._decode(self.ids[self.prefix : self.read])
        new_text = self._decode(self.ids[self.prefix :])
        if len(new_text) > len(prefix_text) and not new_text.endswith(REPLACEMENT):
            self.prefix, self.read = self.read, len(self.ids)
            return new_text[len(prefix_text) :]
        return ""

    def flush(self) -> str:
        """Whatever is still held (an incomplete character decodes as U+FFFD)."""
        prefix_text = self._decode(self.ids[self.prefix : self.read])
        new_text = self._decode(self.ids[self.prefix :])
        self.prefix = self.read = len(self.ids)
        return new_text[len(prefix_text) :] if len(new_text) > len(prefix_text) else ""


class TextStream:
    def __init__(self, tokenizer: Tokenizer, strip: bool = True, drop_first_line: bool = False):
        self.decoder = IncrementalDecoder(tokenizer)
        self.strip = strip
        self.drop_first_line = drop_first_line
        self.started = False
        self.pending = ""  # trailing whitespace held back

    def _text(self, delta: str) -> str:
        if self.drop_first_line:
            newline = delta.find("\n")
            if newline < 0:
                return ""
            delta, self.drop_first_line = delta[newline + 1 :], False
        if not self.strip:
            return delta
        if not self.started:
            delta = delta.lstrip()
            if not delta:
                return ""
            self.started = True
        combined = self.pending + delta
        body = combined.rstrip()
        self.pending = combined[len(body) :]
        return body

    def push(self, token_id: int) -> str:
        delta = self.decoder.push(token_id)
        return self._text(delta) if delta else ""

    def close(self) -> str:
        """The rest of the segment; trailing whitespace is dropped."""
        tail = self.decoder.flush()
        out = self._text(tail) if tail else ""
        self.pending = ""
        return out
