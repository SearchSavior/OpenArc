"""Incremental detokenization of one output bucket (a reasoning block, a content run...).

The parser has already cut the ids into buckets by token id; this module only turns a bucket's ids into text.

``IncrementalDecoder`` turns token ids into text deltas without re-decoding the whole segment each step: it decodes
from the previous token on (so word-initial spaces survive Metaspace / byte-level decoders) and holds a delta back
while it ends in an incomplete UTF-8 sequence (``U+FFFD``).

``TextStream`` drops the template's framing at the bucket's edges by id: the architecture's standalone newline
tokens (``vocab.NEWLINE`` / ``DOUBLE_NEWLINE``) that templates write around boundaries (``<think>\\n``,
``\\n</think>\\n\\n``). Leading framing ids are dropped; trailing ones are held until a non-framing id follows (then
they are text) or the bucket ends (then they are dropped). A newline the tokenizer merged into another token
(``.\\n``) is that token's text and stays.
"""

from __future__ import annotations

from typing import FrozenSet, List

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
    def __init__(self, tokenizer: Tokenizer, framing: FrozenSet[int] = frozenset()):
        self.decoder = IncrementalDecoder(tokenizer)
        self.framing = framing
        self.started = False
        self.held: List[int] = []  # trailing framing ids

    def push(self, token_id: int) -> str:
        token_id = int(token_id)
        if token_id in self.framing:
            if self.started:
                self.held.append(token_id)
            return ""
        self.started = True
        out = "".join(self.decoder.push(t) for t in self.held)
        self.held = []
        return out + self.decoder.push(token_id)

    def close(self) -> str:
        """The rest of the bucket; held trailing framing is dropped."""
        self.held = []
        return self.decoder.flush()
