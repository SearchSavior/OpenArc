"""From slot logits to the API's typed answers: option probabilities, pointer spans, calibration, boxes.

- An option answer (noul, choice, score) is a softmax over its options' best token forms, through the checkpoint's
  calibrated temperature. A typed answer reads raw, then its own calibration table maps its probabilities.
- A read (text, number, date) points at the state: each answer slot's hidden state scored against the state's token
  positions, a start and an end, the likeliest span within its cap, or position 0 for nothing.
- A box is a presence and four edges, each edge a distribution over a grid of fractions of the picture.
"""

from __future__ import annotations

import json
import math
from bisect import bisect_left
from dataclasses import dataclass, field
from functools import lru_cache
from itertools import accumulate
from pathlib import Path
from typing import Callable, Sequence

import numpy as np

from src.engine.openvino.d1.parsing import parse_date, parse_number, written_unit
from src.engine.openvino.d1.prompt import EDGE_CODES, THOUSANDTHS, Codes, Grid

SCORE_READOUTS = ("median", "mean", "argmax")
# an explicit "I don't know" option: its description (else its name) says so
IDK_TEXTS = frozenset({"i don't know", "i do not know", "i don't know the answer", "i do not know the answer"})
BOX_DRAWS = 512  # boxes drawn from a box's edge distributions for its confidence


# --------------------------------------------------------------------------- #
# calibration
# --------------------------------------------------------------------------- #


def through(value: float, knots: Sequence[Sequence[float]] | None) -> float:
    """`value` through increasing (raw, calibrated) knots: linear between them, flat past the ends."""
    if not knots:
        return value
    index = bisect_left([raw for raw, _ in knots], value)
    if index == 0:
        return knots[0][1]
    if index == len(knots):
        return knots[-1][1]
    (a, pa), (b, pb) = knots[index - 1], knots[index]
    return pa + (value - a) * (pb - pa) / (b - a)


@dataclass
class Calibration:
    """A checkpoint's `calibration.json`: option answers' temperatures (global and per bucket), and monotone tables
    for typed answers (`found:text`, `found:box`, `box`, `multiple`, `estimate`, ...)."""

    default: float = 1.0
    temperatures: dict[str, float] = field(default_factory=dict)
    tables: dict[str, list[list[float]]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: str | Path) -> "Calibration":
        data = json.loads(Path(path).read_text())
        return cls(data.get("default", 1.0), data.get("temperatures", {}), data.get("tables", {}))

    def temperature(self, bucket: str) -> float:
        return self.temperatures.get(bucket, self.default)

    def through(self, name: str, value: float) -> float:
        return through(value, self.tables.get(name))

    def level(self, name: str, share: float) -> float:
        """The level whose observed share is `share`: the table read backwards."""
        return through(share, [[y, x] for x, y in self.tables.get(name) or ()])


# --------------------------------------------------------------------------- #
# slots
# --------------------------------------------------------------------------- #


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(-1, keepdims=True))
    return e / e.sum(-1, keepdims=True)


@lru_cache(maxsize=4096)
def _gather(codes: Codes) -> tuple[np.ndarray, np.ndarray]:
    tokens, forms = codes.table
    return np.asarray(tokens), np.asarray(forms)


def option_probabilities(codes: Codes, logits: np.ndarray, calibration: Calibration | None) -> list[float]:
    """One slot's option probabilities from its logits over the vocabulary: each option's best form, over the
    calibrated temperature for an option answer."""
    tokens, forms = _gather(codes)
    scores = logits[tokens].astype(np.float64)[forms].max(-1)
    if codes.bucket is not None and calibration is not None:
        scores = scores / calibration.temperature(codes.bucket)
    return softmax(scores).tolist()


def log_softmax(x: np.ndarray) -> np.ndarray:
    m = x.max(-1, keepdims=True)
    return x - m - np.log(np.exp(x - m).sum(-1, keepdims=True))


def span_logits(starts: np.ndarray, ends: np.ndarray, states: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """A read's start and end slots [2, D] against its state positions [T, D], over the valid ones: [2, T]."""
    logits = np.stack((starts, ends)).astype(np.float64) @ states.astype(np.float64).T / math.sqrt(states.shape[-1])
    return np.where(valid[None], logits, -np.inf)


def window_max(x: np.ndarray, width: int) -> np.ndarray:
    """max(x[i:i + width]) for every i, past the end -inf: in O(n) (van Herk / Gil-Werman)."""
    n = len(x)
    padded = np.concatenate([x, np.full((-n) % width + width, -np.inf)]).reshape(-1, width)
    prefix = np.maximum.accumulate(padded, axis=1).ravel()
    suffix = np.maximum.accumulate(padded[:, ::-1], axis=1)[:, ::-1].ravel()
    return np.maximum(suffix[:n], prefix[width - 1:width - 1 + n])


def best_span(logits: np.ndarray, cap: int) -> tuple[tuple[int, int], float]:
    """A read's span from its start and end scores [2, T]: P(found) is 1 - P(start at 0); when found, the likeliest
    (start, end) with end - start < cap; (0, 0) for nothing."""
    start, end = log_softmax(logits)
    found = float(-np.expm1(start[0]))
    width = logits.shape[1]
    if width == 1 or found < 0.5:
        return (0, 0), found
    cap = min(cap, width - 1)
    first = int(np.argmax(start[1:] + window_max(end[1:], cap))) + 1
    last = first + int(np.argmax(end[first:first + cap]))
    return (first, last), found


# --------------------------------------------------------------------------- #
# option answers
# --------------------------------------------------------------------------- #


def abstain_option(criteria: dict) -> str | None:
    for name, text in criteria.items():
        if str(text or name).strip().lower().replace("’", "'").rstrip(".!") in IDK_TEXTS:
            return name
    return None


def choice_index(probs: Sequence[float], abstain: int | None, abstain_below: float | None) -> int:
    """The likeliest option, or the "I don't know" one when the best other holds under `abstain_below` of the
    other options' mass."""
    best = max(range(len(probs)), key=probs.__getitem__)
    if abstain is None or abstain_below is None:
        return best
    others = [p for i, p in enumerate(probs) if i != abstain]
    total = sum(others)
    return abstain if total <= 0 or max(others) < abstain_below * total else best


def score_level(probs: Sequence[float], readout: str) -> int:
    total = sum(probs) or 1.0
    if readout == "mean":
        return max(0, min(len(probs) - 1, int(round(sum(i * p / total for i, p in enumerate(probs))))))
    if readout == "median":
        mass = 0.0
        for i, p in enumerate(probs):
            mass += p / total
            if mass >= 0.5:
                return i
        return len(probs) - 1
    if readout == "argmax":
        return max(range(len(probs)), key=probs.__getitem__)
    raise ValueError(f"score_readout is one of {SCORE_READOUTS}, not {readout!r}")


def noul_answer(probs: Sequence[float]) -> dict:
    return {"type": "noul", "noul": probs[0]}


def choice_answer(criteria: dict, probs: Sequence[float], abstain_below: float | None = None) -> dict:
    names = list(criteria)
    idk = abstain_option(criteria) if abstain_below is not None else None
    pick = choice_index(probs, None if idk is None else names.index(idk), abstain_below)
    return {"type": "choice", "choice": names[pick], "confidence": probs[pick], "probabilities": dict(zip(names, probs))}


def multiple_answer(criteria: dict, yes: Sequence[float], calibration: Calibration | None) -> dict:
    """Each option its own P(yes), through the `multiple` table; the options at 0.5 or above."""
    probs = [calibration.through("multiple", p) if calibration else p for p in yes]
    return {"type": "choice", "choices": [name for name, p in zip(criteria, probs) if p >= 0.5],
            "probabilities": dict(zip(criteria, probs))}


def score_answer(levels: Sequence[str], probs: Sequence[float], readout: str) -> dict:
    best = max(range(len(probs)), key=probs.__getitem__)
    score = sum(i * p for i, p in enumerate(probs)) if readout == "mean" else float(score_level(probs, readout))
    return {"type": "score", "score": score, "confidence": probs[best],
            "probabilities": {str(i): p for i, p in enumerate(probs)},
            "legend": {str(i): text for i, text in enumerate(levels)}}


# --------------------------------------------------------------------------- #
# typed answers
# --------------------------------------------------------------------------- #


def grid_quantiles(grid: Grid, probs: Sequence[float], level: Callable[[float], float] | None = None) -> dict:
    """The p10, median and p90 values; `level` maps a quantile to the level it is read at (calibration)."""
    total = math.fsum(probs)
    out, mass = {}, 0.0
    at = [(key, level(q) if level else q) for key, q in (("p10", 0.1), ("median", 0.5), ("p90", 0.9))]
    for value, p in zip(grid.values, probs):
        mass += p / total
        for key, quantile in at:
            if key not in out and mass >= quantile:
                out[key] = value
    for key, _ in at:  # a level the summed mass falls short of by rounding: the last value
        out.setdefault(key, grid.values[-1])
    return out


def estimate_answer(grid: Grid, unit: str | None, probs: Sequence[float], calibration: Calibration | None) -> dict:
    level = (lambda share: calibration.level("estimate", share)) if calibration else None
    q = grid_quantiles(grid, probs, level)
    return {"type": "number", "number": q["median"], "interval": [q["p10"], q["p90"]], "unit": unit}


def read_answer(kind: str, unit: str | None, read: dict, context: str, calibration: Calibration | None) -> dict:
    """A text, number or date read: its value parsed in the state when found (calibrated `found` at 0.5)."""
    found = calibration.through(f"found:{kind}", read["found"]) if calibration else read["found"]
    present = found >= 0.5
    text = read["text"] if present else None
    span = read["span"] if present else None
    value, out_unit = text, unit
    if text is not None and kind == "number":
        out_unit = unit or written_unit(text)
        value = parse_number(text, context, unit=unit)
    elif text is not None and kind == "date":
        value, _ = parse_date(text, context)
    result = {"type": kind, kind: value, "span": span, "found": found}
    if kind != "text":
        result["text"] = text
    if present and "path" in read:
        result["path"] = read["path"]
    if kind == "number":
        result["unit"] = out_unit
    return result


def edge_grid_of(distribution: Sequence[float]) -> Grid:
    return THOUSANDTHS if len(distribution) == THOUSANDTHS.size else EDGE_CODES


def ordered(a: float, b: float, grid: Grid) -> tuple[float, float]:
    """Two edges of one axis, the second below or right of the first: crossed ones become one bin about their
    middle."""
    if a < b:
        return a, b
    half = grid.step / 2
    middle = min(1 - half, max(half, (a + b) / 2))
    return middle - half, middle + half


def rectangle(edges: Sequence[float], grid: Grid) -> dict[str, float]:
    top, bottom = ordered(edges[0], edges[1], grid)
    left, right = ordered(edges[2], edges[3], grid)
    return {"top": top, "bottom": bottom, "left": left, "right": right}


def iou(a: dict, b: dict) -> float:
    def area(box):
        return (box["bottom"] - box["top"]) * (box["right"] - box["left"])

    overlap = (max(0.0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"]))
               * max(0.0, min(a["right"], b["right"]) - max(a["left"], b["left"])))
    return overlap / (area(a) + area(b) - overlap)


@lru_cache(maxsize=1)
def halton() -> tuple[tuple[float, ...], ...]:
    """`BOX_DRAWS` points of a 4D Halton sequence: the same draws every call."""
    def radical_inverse(i: int, base: int) -> float:
        value, scale = 0.0, 1.0
        while i:
            i, digit = divmod(i, base)
            scale /= base
            value += digit * scale
        return value

    return tuple(tuple(radical_inverse(i, base) for base in (2, 3, 5, 7)) for i in range(1, BOX_DRAWS + 1))


def box_confidence(edges: Sequence[Sequence[float]], box: dict) -> float:
    """The share of boxes drawn from the edge distributions (through each CDF) with IoU >= 0.5 against `box`."""
    cdfs = [list(accumulate(p / total for p in row)) for row, total in zip(edges, map(math.fsum, edges))]
    grid = edge_grid_of(edges[0])
    values = grid.values
    hits = sum(iou(rectangle([values[min(grid.size - 1, bisect_left(cdf, u))] for cdf, u in zip(cdfs, point)], grid),
                   box) >= 0.5 for point in halton())
    return hits / BOX_DRAWS


def crossing(probs: Sequence[float], grid: Grid) -> float:
    """Where the CDF crosses one half, each bin's mass spread evenly over it."""
    total, mass = math.fsum(probs), 0.0
    for value, p in zip(grid.values, probs):
        share = p / total
        if share > 0 and mass + share >= 0.5:
            return min(grid.high, max(grid.low, value - grid.step / 2 + (0.5 - mass) / share * grid.step))
        mass += share
    return grid.high


def box_edges(edges: Sequence[Sequence[float]], read: str) -> dict[str, float]:
    """The box at its edges' medians: each its bin's value (`median`), or where the CDF crosses one half (`interp`)."""
    grid = edge_grid_of(edges[0])
    if read == "interp":
        return rectangle([crossing(row, grid) for row in edges], grid)
    return rectangle([grid_quantiles(grid, row)["median"] for row in edges], grid)


def _through(calibration: Calibration | None) -> Callable[[str, float], float]:
    return calibration.through if calibration else (lambda name, value: value)


def box_answer(slots: Sequence[Sequence[float]], calibration: Calibration | None, read: str = "median") -> dict:
    """slots: presence [yes, no], then the four edges' distributions."""
    calibrate = _through(calibration)
    found = calibrate("found:box", slots[0][0])
    if found < 0.5:
        return {"type": "box", "box": None, "found": found, "confidence": 0.0}
    box = box_edges(slots[1:], read)
    return {"type": "box", "box": box, "found": found, "confidence": calibrate("box", box_confidence(slots[1:], box))}


def boxes_answer(slots: Sequence[Sequence[float]], calibration: Calibration | None, read: str = "median") -> dict:
    """Blocks of a presence and four edges: block k's presence is P(count >= k), kept decreasing; the blocks at 0.5
    or above, in reading order (left edge, then top)."""
    calibrate = _through(calibration)
    presence, below = [], 1.0
    for k in range(0, len(slots), 5):
        below = min(below, calibrate("found:boxes", slots[k][0]))
        presence.append(below)
    out = []
    for k, found in enumerate(presence):
        if found < 0.5:
            break
        block = slots[5 * k + 1:5 * k + 5]
        box = box_edges(block, read)
        out.append({"box": box, "found": found, "confidence": calibrate("boxes", box_confidence(block, box))})
    out.sort(key=lambda b: (b["box"]["left"], b["box"]["top"]))
    return {"type": "boxes", "boxes": out, "count": len(out), "at_least": bool(out) and len(out) == len(presence),
            "presence": presence}
