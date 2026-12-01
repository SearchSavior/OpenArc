"""d1 prompts: what the model reads, and where each answer is read off.

A request is a state and its named questions. The state (and its media) is rendered once; each question follows it as
its own suffix, ending at answer slots: a token whose logits over a few option tokens give the answer, or whose hidden
state points at the state's tokens (a read). Under d1's set attention the questions of a state are packed after it,
`[state][q1]..[qN]`, `set_size` at a time, and read in one pass.

The prompt strings are the protocol the checkpoints were trained on, reproduced from Liquid AI's d1 model code (LFM
Open License v1.0); a change to any of them changes the answers.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_right
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Sequence

from src.engine.openvino.d1.tokenizer import D1Tokenizer
from src.server.schemas.modeling.contract_d1 import (
    BoxesQuestion,
    BoxQuestion,
    ChoiceQuestion,
    NoulQuestion,
    NumberQuestion,
    ReadQuestion,
    ScoreQuestion,
)

IM_START, IM_END = "<|im_start|>", "<|im_end|>"
LEAD = "<think></think>"  # what LFM3's chat template writes before a non-thinking reply
QUESTION_HEADER = "QUESTION:\n"  # opens each question after a state
SPOKEN = ""  # a spoken question's place in its text, until its clip's markup replaces it
LETTERS = tuple(chr(ord("A") + i) for i in range(26))
YES_FORMS, NO_FORMS = ("yes", "Yes", "YES"), ("no", "No", "NO")
INSTANCES = 16  # a boxes question's blocks without `max` (prompt 1 trained 16, and says so)
MAX_INSTANCES = 64  # the most a prompt-2 checkpoint's `max` asks
EDGES = ("top", "bottom", "left", "right")
SPAN_CAPS = {"text": 512, "number": 32, "date": 32}  # a read's longest span, in tokens
# option codes a checkpoint falls back on when a code is not one token: letters, then digit pairs, ...
FALLBACK_CODES = (list(LETTERS) + [f"{i:02d}" for i in range(100)] + [chr(c) for c in range(ord("a"), ord("z") + 1)]
                  + [f"#{i}" for i in range(200)] + [a + b for a in LETTERS for b in LETTERS])


@dataclass(frozen=True)
class Settings:
    """What a checkpoint's config records about its prompt (`d1_*` keys)."""

    codes: int = 1  # option code scheme past 26 options: 00.. (1) or A..Z, AA.. (2)
    numbers: bool = False  # grids read as the tokenizer's own number tokens
    prompt: int = 1  # prompt version: boxes' wording and their most blocks
    box_edges: str = "median"  # how a box edge is read off its distribution: median or interp
    set_size: int = 4  # questions packed after one state

    @classmethod
    def from_config(cls, config: dict) -> "Settings":
        attention = config.get("d1_attention", "causal")
        if attention != "set":
            raise ValueError(f"this engine serves d1's set attention, the checkpoint records {attention!r}")
        out = cls(config.get("d1_codes", 1), bool(config.get("d1_numbers", False)), config.get("d1_prompt", 1),
                  config.get("d1_box_edges") or "median", config.get("d1_set_size", 4))
        if out.prompt not in (1, 2) or out.box_edges not in ("median", "interp"):
            raise ValueError(f"unknown d1 prompt {out.prompt} or box edge read {out.box_edges!r}")
        return out

    @property
    def most_blocks(self) -> int:
        return INSTANCES if self.prompt == 1 else MAX_INSTANCES


# --------------------------------------------------------------------------- #
# grids: an estimate's values and a box edge's
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Grid:
    """`size` equally spaced values from low to high."""

    low: float
    high: float
    size: int = 128

    @property
    def step(self) -> float:
        return (self.high - self.low) / (self.size - 1)

    @property
    def values(self) -> tuple[float, ...]:
        return tuple(self.low + i * self.step for i in range(self.size - 1)) + (self.high,)


EDGE_CODES = Grid(0, 1)  # a box edge as 128 codes
THOUSANDTHS = Grid(0, 0.999, 1000)  # a box edge as the numbers 0-999 ("1000" takes two tokens)


def estimate_grid(q: NumberQuestion) -> Grid:
    """An estimate's grid: `step` apart, at most 128 values (a finer step is read on 128)."""
    low, high = q.range
    return Grid(low, high, 128 if q.step is None else min(128, round((high - low) / q.step) + 1))


# --------------------------------------------------------------------------- #
# slots: where an answer is read, and over which tokens
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Codes:
    """A slot read over vocabulary tokens: one group of token ids per option, each option scored by its best form.
    `bucket` names the calibration temperature of an option answer; typed answers read raw (`bucket` None)."""

    groups: tuple[tuple[int, ...], ...]
    bucket: str | None = None

    @property
    def table(self) -> tuple[tuple[int, ...], tuple[tuple[int, ...], ...]]:
        return _table(self.groups)


@dataclass(frozen=True)
class Pointer:
    """A read's start or end: scored against the state's token positions."""


@lru_cache(maxsize=4096)
def _table(groups: tuple[tuple[int, ...], ...]):
    """Every token once, and each group's forms as positions among them (a short group repeats its first form)."""
    tokens = tuple(dict.fromkeys(i for g in groups for i in g))
    at = {t: k for k, t in enumerate(tokens)}
    width = max(map(len, groups))
    return tokens, tuple(tuple(at[i] for i in g) + (at[g[0]],) * (width - len(g)) for g in groups)


class Vocabulary:
    """The checkpoint's option tokens: single-token codes, yes/no, digits and numbers, memoised."""

    def __init__(self, tokenizer: D1Tokenizer, settings: Settings):
        self.tok, self.settings = tokenizer, settings
        self.aliases = lru_cache(maxsize=4096)(self._aliases)
        self.number_groups = lru_cache(maxsize=256)(self._number_groups)
        self.edge_grid, self.edge_scale = ((THOUSANDTHS, 1000) if settings.numbers
                                           and self.number_groups(THOUSANDTHS, 1000) is not None else (EDGE_CODES, 1))

    def ids(self, texts: Sequence[str]) -> tuple[int, ...]:
        """The texts that encode to one token, as distinct token ids in order."""
        return tuple(dict.fromkeys(i for i in map(self.tok.single, texts) if i is not None))

    def codes(self, labels: Sequence[str]) -> list[str]:
        """Native letters when the labels are letters, else A..Z, else the scheme's codes."""
        labels = [str(x).strip() for x in labels]
        if labels and all(len(k) == 1 and k.isalpha() for k in labels):
            return labels
        if len(labels) <= 26:
            return list(LETTERS[:len(labels)])
        if self.settings.codes == 2:
            return (list(LETTERS) + [a + b for a in LETTERS for b in LETTERS])[:len(labels)]
        return [f"{i:02d}" for i in range(len(labels))]

    def _aliases(self, labels: tuple[str, ...]) -> tuple[tuple[str, int], ...]:
        """Each label's distinct single-token code, falling back on the pool for a code that is not one token."""
        used, out = set(), []

        def take(code: str) -> bool:
            tid = self.tok.single(code)
            if tid is None or tid in used:
                return False
            used.add(tid)
            out.append((code, tid))
            return True

        for code in self.codes(labels):
            if not take(code) and not any(take(c) for c in FALLBACK_CODES):
                raise ValueError(f"no single-token code left for {len(labels)} options")
        return tuple(out)

    def _number_groups(self, grid: Grid, scale: int) -> tuple[tuple[int, ...], ...] | None:
        """Each grid value times `scale` as one number token, plain and after a space; None when a value is not an
        integer or takes more than one token."""
        groups = []
        for value in grid.values:
            n = round(value * scale)
            if not math.isclose(n, value * scale, abs_tol=1e-6) or self.tok.single(str(n)) is None:
                return None
            groups.append(self.ids((str(n), f" {n}")))
        return tuple(groups)

    # the readouts of each kind of slot

    def noul(self, bucket: str | None = "noul") -> Codes:
        yes, no = self.ids(YES_FORMS), self.ids(NO_FORMS)
        if not yes or not no:
            raise RuntimeError("the tokenizer has no single-token yes/no")
        return Codes((yes, no), bucket)

    def score(self, levels: int, bucket: str | None = None) -> Codes:
        groups = tuple(self.ids([str(i)]) for i in range(levels))
        if not all(groups):
            raise RuntimeError(f"a score of {levels} levels needs single-token digits")
        return Codes(groups, bucket if bucket is not None else f"score:{levels}")

    def choice(self, labels: Sequence[str], bucket: str | None = "") -> Codes:
        groups = tuple((tid, *(i for i in self.ids([f" {code}"]) if i != tid))
                       for code, tid in self.aliases(tuple(labels)))
        return Codes(groups, choice_bucket(len(labels)) if bucket == "" else bucket)

    def grid(self, grid: Grid, scale: int = 1) -> Codes:
        """A grid's slot, read raw: the checkpoint's number tokens where it reads numbers, else digits or codes."""
        if self.settings.numbers and (groups := self.number_groups(grid, scale)) is not None:
            return Codes(groups)
        if grid.size <= 10:  # the grid's digits, as a score reads them
            return Codes(self.score(grid.size).groups)
        return Codes(self.choice([str(i) for i in range(grid.size)]).groups)  # its codes, as a choice reads them

    def grid_is_numbers(self, grid: Grid, scale: int = 1) -> bool:
        return self.settings.numbers and self.number_groups(grid, scale) is not None


def choice_bucket(k: int) -> str:
    return "choice:small" if k <= 3 else "choice:mid" if k <= 8 else "choice:large" if k <= 26 else "choice:inventory"


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #


def state_block(state: Any) -> str:
    """The state as the block before the questions: a string as written, any other JSON value as indented JSON."""
    if isinstance(state, str):
        return f"{state}\n\n"
    return json.dumps(state, ensure_ascii=False, indent=2) + "\n\n"


def state_text(state: Any) -> str:
    """The state as rendered, without its blank line: what a read's span offsets index."""
    return state_block(state)[:-2]


def prefix_text(tok: D1Tokenizer, state: Any, media: str = "") -> str:
    """Everything before the first question: the user turn, its media's markup, then the state (none for None)."""
    body = "" if state is None else f"{tok.plain(state_block(state))}\n{QUESTION_HEADER}"
    return f"{tok.bos_token}{IM_START}user\n{media}{body}"


def question_header(state: Any) -> str:
    """What opens each further question packed after the state."""
    return "" if state is None else QUESTION_HEADER


def said(q) -> str:
    return q.instructions if isinstance(q.instructions, str) else SPOKEN


def edge_legend(vocab: Vocabulary) -> str:
    if vocab.edge_scale > 1:
        return ("Each edge is a number from 0 to 999, in thousandths of the picture: top and bottom from its top edge, "
                "left and right from its left edge.")
    codes = [code for code, _ in vocab.aliases(tuple(str(i) for i in range(vocab.edge_grid.size)))]
    return (f"Each edge is a code on a {vocab.edge_grid.size}-value scale: {codes[0]} is 0 (top or left), {codes[-1]} is "
            "1 (bottom or right). Values are equally spaced.")


def question_block(vocab: Vocabulary, q) -> str:
    """A question's text, before the assistant turn."""
    if isinstance(q, BoxQuestion):
        one = "one number" if vocab.grid_is_numbers(vocab.edge_grid, vocab.edge_scale) else "one code"
        return (f"{said(q)}\n\nPresence is yes or no. {edge_legend(vocab)} Reply with yes or no at present, "
                f"then {one} at top, bottom, left and right.")
    if isinstance(q, BoxesQuestion):
        most = f"{INSTANCES} at most, " if vocab.settings.prompt == 1 else ""
        return (f"{said(q)}\n\nEvery one of them, {most}in reading order (left edge, then top). "
                f"Present k is yes when there are at least k. {edge_legend(vocab)} Reply with yes or no at each "
                "present, then its top, bottom, left and right.")
    if isinstance(q, NumberQuestion) and q.estimate:
        grid = estimate_grid(q)
        unit = f" {q.unit}" if q.unit is not None else ""
        if vocab.grid_is_numbers(grid):
            return (f"{said(q)}\n\nEstimate from {grid.low:g} to {grid.high:g}{unit}, in steps of {grid.step:g}. "
                    "Reply with the number only.")
        codes = ([str(i) for i in range(grid.size)] if grid.size <= 10
                 else [code for code, _ in vocab.aliases(tuple(str(i) for i in range(grid.size)))])
        return (f"{said(q)}\n\nEstimate from {grid.low:g} to {grid.high:g}{unit} on {grid.size} equally spaced values, "
                f"step {grid.step:g}: {codes[0]} is {grid.low:g}, {codes[-1]} is {grid.high:g}. Reply with the code only.")
    if isinstance(q, (ReadQuestion, NumberQuestion)):
        unit = f" (unit: {q.unit})" if q.type == "number" and q.unit else ""
        return f"{said(q)}\n\nRead the {q.type}{unit} from the state, or nothing if it is absent."
    if isinstance(q, ChoiceQuestion):
        labels = list(q.criteria)
        if q.multiple:
            lines = "\n".join(f"{json.dumps(name, ensure_ascii=False)}: {q.criteria[name] or name}" for name in labels)
            return f"{said(q)}\n\nOptions:\n{lines}\n\nReply with yes or no for each option."
        lines = "\n".join(f"{code} {q.criteria[label] or label.replace('_', ' ')}"
                          for (code, _), label in zip(vocab.aliases(tuple(labels)), labels))
        return f"{said(q)}\n\nOptions:\n{lines}\n\nReply with the option code only."
    if isinstance(q, NoulQuestion):
        given = q.criteria is not None and q.criteria.model_fields_set  # an empty criteria object says nothing
        extra = f"\nYes: {q.criteria.yes}\nNo: {q.criteria.no}" if given else ""
        return f"{said(q)}{extra}\n\nReply with yes or no only."
    if isinstance(q, ScoreQuestion):
        legend = "\n".join(f"{i} {name}" for i, name in enumerate(q.criteria))
        return f"{said(q)}\n\n{legend}\n\nReply with a single digit 0-{len(q.criteria) - 1} only."
    raise TypeError(f"unknown question {type(q).__name__}")


def is_read(q) -> bool:
    """A text, number or date read from the state (a number with a range is an estimate instead)."""
    return isinstance(q, ReadQuestion) or isinstance(q, NumberQuestion) and not q.estimate


def blocks(q: BoxesQuestion) -> int:
    return INSTANCES if q.max is None else q.max


def slots(vocab: Vocabulary, q) -> tuple[Codes | Pointer, ...]:
    """Each answer slot's readout, in the order the suffix lays them out."""
    if is_read(q):
        return Pointer(), Pointer()
    if isinstance(q, NumberQuestion):
        return (vocab.grid(estimate_grid(q)),)
    if isinstance(q, (BoxQuestion, BoxesQuestion)):  # a presence and four edges, a block per instance
        box = (vocab.noul(None), *(vocab.grid(vocab.edge_grid, vocab.edge_scale) for _ in EDGES))
        return box * (blocks(q) if isinstance(q, BoxesQuestion) else 1)
    if isinstance(q, ChoiceQuestion) and q.multiple:
        return tuple(vocab.noul(None) for _ in q.criteria)
    if isinstance(q, ChoiceQuestion):
        return (vocab.choice(list(q.criteria)),)
    if isinstance(q, ScoreQuestion):
        return (vocab.score(len(q.criteria)),)
    return (vocab.noul(),)


def suffix(vocab: Vocabulary, q) -> tuple[str, list[int]]:
    """The question and the assistant turn up to its answer slots, and each slot's token offset from the suffix's
    last token (0 the last)."""
    tok = vocab.tok
    body = question_block(vocab, q)
    if is_read(q):
        return marked(tok, body, ["start", "end"])
    if isinstance(q, BoxQuestion):
        return marked(tok, body, ["present", *EDGES])
    if isinstance(q, BoxesQuestion):
        n = blocks(q)
        # the last block ends on the newline a next block would follow, where the colon and it are one token
        return marked(tok, body, [f"{name} {k}" for k in range(1, n + 1) for name in ("present", *EDGES)],
                      "\n" if n < INSTANCES or vocab.settings.prompt > 1 else "")
    if isinstance(q, ChoiceQuestion) and q.multiple:
        return marked(tok, body, [json.dumps(name, ensure_ascii=False) for name in q.criteria])
    return f"{tok.plain(body)}{IM_END}\n{IM_START}assistant\n{LEAD}", [0]


def marked(tok: D1Tokenizer, body: str, names: Sequence[str], after: str = "") -> tuple[str, list[int]]:
    """A suffix ending in named answer markers (`name:` lines), each slot the token holding its colon; `after`,
    whitespace the last colon token takes where the tokenizer writes the two as one."""
    if len(set(names)) != len(names) or any(not n or "\n" in n for n in names):
        raise ValueError("slot names must be distinct nonempty single lines")
    text = f"{tok.plain(body)}{IM_END}\n{IM_START}assistant\n{LEAD}"
    ends = []
    for i, name in enumerate(names):
        text += ("\n" if i else "") + tok.plain(name) + ":"
        ends.append(len(text))
    if after and tok.decode(tok.encode(text + after)[-1:]).rstrip().endswith(":"):
        text += after
    ids, offsets = tok.encode_offsets(text)
    out = []
    for chars in ends:
        at = [(i, stop) for i, (start, stop) in enumerate(offsets) if start <= chars - 1 < stop]
        if len(at) != 1:
            raise ValueError("a slot marker must have an exact colon token")
        end, stop = at[0]
        if text[chars:stop].strip() or not tok.decode([ids[end]]).rstrip().endswith(":"):
            raise ValueError("a slot marker's token must end with its colon")
        out.append(end - len(ids) + 1)
    return text, out


# --------------------------------------------------------------------------- #
# reads: a state's token positions as characters of the state
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class StatePositions:
    """Each token position of a row as the span of the state it covers, None for a template, media or question
    token; position 0 (the row's first token) stands for nothing."""

    text: str
    offsets: tuple[tuple[int, int] | None, ...]
    paths: tuple[tuple[int, int, str], ...] = ()

    @property
    def pointer_mask(self) -> list[bool]:
        """The positions a read may point at, up to the last of them."""
        valid = [i == 0 or span is not None for i, span in enumerate(self.offsets)]
        return valid[:max(i for i, v in enumerate(valid) if v) + 1]

    def read(self, first: int, last: int, cap: int) -> dict:
        """The state's characters from token `first` to token `last`, trimmed of the space a token carries and
        clipped to the one JSON string they lie in (decoded, with its JSON Pointer `path`)."""
        if first == last == 0:
            return {"text": None, "span": None}
        if not 0 < first <= last < len(self.offsets) or last - first >= cap:
            raise ValueError("invalid pointer endpoints")
        a, b = self.offsets[first], self.offsets[last]
        if a is None or b is None:
            raise ValueError("a read must lie in the state's text")
        span = [a[0], b[1]]
        while span[0] < span[1] and self.text[span[0]].isspace():
            span[0] += 1
        while span[1] > span[0] and self.text[span[1] - 1].isspace():
            span[1] -= 1
        held = [(start, end, path) for start, end, path in self.paths if start < span[1] and span[0] < end]
        if len(held) == 1:
            start, end, path = held[0]
            span = [max(span[0], start), min(span[1], end)]
            return {"text": json_text(self.text[slice(*span)]), "span": span, "path": path}
        return {"text": self.text[slice(*span)], "span": span}


def state_positions(tok: D1Tokenizer, state: Any, prefix: str, text: str,
                    offsets: Sequence[tuple[int, int]]) -> StatePositions:
    """Align a row's tokens (`offsets`, of `text`, which starts with `prefix`) to the state as rendered."""
    if state is None:
        boundaries, start = [0], len(prefix)
    else:
        escaped, boundaries = tok.plain_offsets(state_block(state))
        tail = escaped + "\n" + question_header(state)
        if not prefix.endswith(tail):
            raise ValueError("the state's rendering differs from the prompt")
        start = len(prefix) - len(tail)
    rendered = state_text(state) if state is not None else ""
    stop = start + bisect_right(boundaries, len(rendered)) - 1
    spans = []
    for a, b in offsets:
        span = None
        lo, hi = max(a, start), min(b, stop)
        if lo < hi and not text[a:lo].strip() and not text[hi:b].strip():
            left, right = boundaries[lo - start], boundaries[hi - start]
            if left < right <= len(rendered) and rendered[left:right].strip():
                span = (left, right)
        spans.append(span)
    if not spans or spans[0] is not None:
        raise ValueError("a row's first token must be a template token, the nothing a read points at")
    paths = string_paths(rendered) if state is not None and not isinstance(state, str) else []
    return StatePositions(rendered, tuple(spans), tuple(paths))


def string_paths(text: str) -> list[tuple[int, int, str]]:
    """The string values of rendered JSON: their spans (quotes excluded) and RFC 6901 pointers."""
    decoder = json.JSONDecoder()
    found = []

    def skip(at: int) -> int:
        while at < len(text) and text[at].isspace():
            at += 1
        return at

    def value(at: int, path: str) -> int:
        at = skip(at)
        if text[at] in "{[":
            close, index = ("}" if text[at] == "{" else "]"), 0
            at = skip(at + 1)
            while text[at] != close:
                if close == "}":
                    key, end = decoder.raw_decode(text, at)
                    at = value(skip(end) + 1, f"{path}/{key.replace('~', '~0').replace('/', '~1')}")
                else:
                    at = value(at, f"{path}/{index}")
                    index += 1
                at = skip(at)
                if text[at] == ",":
                    at = skip(at + 1)
            return at + 1
        item, end = decoder.raw_decode(text, at)
        if isinstance(item, str):
            found.append((at + 1, end - 1, path))
        return end

    value(0, "")
    return found


def json_text(escaped: str) -> str:
    """A slice of a rendered JSON string as the characters it encodes (as is when it cuts an escape)."""
    try:
        return json.loads(f'"{escaped}"')
    except ValueError:
        return escaped


# --------------------------------------------------------------------------- #
# packing: a state and its questions as rows
# --------------------------------------------------------------------------- #


@dataclass
class Row:
    """One sequence of a request: its state and up to `set_size` questions packed after it.

    `ids` the tokens, `state_length` the state's (read both ways), `question_ids` each token's question (1..N, -1 on
    the state), `ends` each question's answer positions, `first` the first question's index in its request."""

    first: int
    ids: list[int]
    state_length: int
    question_ids: list[int]
    ends: list[list[int]]
    media: list = field(default_factory=list)  # the media items whose placeholders this row holds, in order


def pack(tok: D1Tokenizer, prefix: str, suffixes: Sequence[str], header: str, slot_offsets: Sequence[Sequence[int]],
         with_offsets: bool = False) -> tuple[list[int], int, list[int], list[list[int]], list | None, str]:
    """The prefix and the first question tokenized as one prompt (exactly its lone-question row), each further
    question its own group, the header then its suffix."""
    text = prefix + suffixes[0]
    if with_offsets:
        ids, offsets = tok.encode_offsets(text)
    else:
        ids, offsets = list(tok.encode(text)), None
    state = len(ids) - len(tok.encode(suffixes[0]))
    question = [-1] * state + [1] * (len(ids) - state)
    ends = [[len(ids) - 1 + o for o in slot_offsets[0]]]
    for k, own_suffix in enumerate(suffixes[1:], 2):
        own = tok.encode(header + own_suffix)
        ids, question = ids + list(own), question + [k] * len(own)
        ends.append([len(ids) - 1 + o for o in slot_offsets[k - 1]])
    return ids, state, question, ends, offsets, text
