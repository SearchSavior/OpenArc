"""Benchmark exported d1 models: the model card's speed table on an OpenVINO device, and agreement with d1's own
PyTorch answers (tests/data/d1/reference_answers_*.json).

    python -m src.engine.openvino.d1.bench models/d1-2B-fp16 models/d1-2B-int8 models/d1-2B-int4 \\
        --reference tests/data/d1/reference_answers_d1-2B.json --runs 10

Latency is the median of `--runs` warm calls. Peak memory is the process's: bench one model a process to read it. Agreement counts the answers whose decision (choice, choices, score
level, read value, estimate median, box count) matches the reference, and the largest probability difference.
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import resource
import statistics
import time
from pathlib import Path

from PIL import Image

from src.engine.openvino.d1.pipeline import D1Pipeline
from src.server.schemas.modeling.contract_d1 import SystemOneInput

DATA = Path(__file__).resolve().parents[4] / "tests" / "data" / "d1"
TEAM = {"type": "choice", "instructions": "Which team should handle this?",
        "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels",
                     "technical": "App or site faults"}}
REFUND = {"type": "noul", "instructions": "Is the customer asking for a refund?"}
URGENCY = {"type": "score", "instructions": "How urgent is this ticket?", "criteria": ["low", "medium", "high"]}
TICKET = "I was charged twice and my parcel never arrived. Please refund one charge."


def picture_url(size: int = 384) -> str:
    image = Image.open(DATA / "shapes.png").convert("RGB").resize((size, size))
    buf = io.BytesIO()
    image.save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def long_state(tokens: int, pipe: D1Pipeline) -> str:
    sentence = "The customer wrote again about the delayed order and the double charge on the card. "
    per = len(pipe.tok.encode(sentence))
    return sentence * max(1, tokens // per)


def scenarios(pipe: D1Pipeline) -> dict[str, list[dict]]:
    """The model card's speed columns, each a list of requests sent in one call."""
    picture = picture_url()
    return {
        "one question": [{"state": TICKET, "questions": {"refund": REFUND}}],
        "3 questions": [{"state": TICKET, "questions": {"refund": REFUND, "team": TEAM, "urgency": URGENCY}}],
        "5K-token state": [{"state": long_state(5000, pipe), "questions": {"refund": REFUND}}],
        "384 px picture": [{"state": None, "images": [picture],
                            "questions": {"square": {"type": "noul", "instructions": "Is there a blue square?"}}}],
        "box": [{"state": None, "images": [picture],
                 "questions": {"square": {"type": "box", "instructions": "Where is the blue square?"}}}],
        "boxes": [{"state": None, "images": [picture],
                   "questions": {"circles": {"type": "boxes", "instructions": "Every red circle."}}}],
        "64 states in one call": [{"state": f"Ticket {i}: {TICKET}", "questions": {"refund": REFUND}} for i in range(64)],
        "64 mixed-length states": [{"state": f"Ticket {i}: " + TICKET * (1 + i % 16), "questions": {"refund": REFUND}}
                                   for i in range(64)],
        "8 pictures in one call": [{"state": None, "images": [picture],
                                    "questions": {"square": {"type": "noul", "instructions": "Is there a blue square?"}}}
                                   for _ in range(8)],
    }


def timed(pipe: D1Pipeline, requests: list[dict], runs: int) -> float:
    parsed = [SystemOneInput.model_validate(r) for r in requests]
    pipe.system_one(parsed)  # warm up: first-use compilation and caches
    times = []
    for _ in range(runs):
        start = time.perf_counter()
        pipe.system_one(parsed)
        times.append(time.perf_counter() - start)
    return statistics.median(times)


def materialize(value):
    if isinstance(value, str) and value.startswith("@"):
        path = (DATA / value[1:]).resolve()
        kind = {".png": "image/png", ".wav": "audio/wav", ".jpg": "image/jpeg"}.get(path.suffix, "application/octet-stream")
        return f"data:{kind};base64," + base64.b64encode(path.read_bytes()).decode()
    if isinstance(value, dict):
        return {k: materialize(v) for k, v in value.items()}
    if isinstance(value, list):
        return [materialize(v) for v in value]
    return value


def decision(answer: dict):
    """What an answer decides, without its probabilities."""
    kind = answer["type"]
    if kind == "choice":
        return answer.get("choice", answer.get("choices"))
    if kind == "score":
        return answer["score"]
    if kind == "noul":
        return answer["noul"] >= 0.5
    if kind == "boxes":
        return answer["count"]
    if kind == "box":
        return answer["box"] is not None
    return answer.get(kind)


def probabilities(answer: dict) -> list[float]:
    out = [answer[k] for k in ("noul", "found", "confidence") if isinstance(answer.get(k), float)]
    out += list(answer.get("probabilities", {}).values()) + list(answer.get("presence", []))
    return out


def agreement(pipe: D1Pipeline, reference: dict) -> dict:
    cases = reference["cases"]
    got = pipe.system_one([SystemOneInput.model_validate(materialize(c["request"])) for c in cases])
    same = total = 0
    worst, edges = 0.0, 0.0
    for case, response in zip(cases, got):
        for name, want in case["response"]["answers"].items():
            have = response["answers"][name]
            total += 1
            same += decision(have) == decision(want)
            pairs = list(zip(probabilities(have), probabilities(want)))
            worst = max([worst] + [abs(a - b) for a, b in pairs])
            if want.get("box") and have.get("box"):
                edges = max(edges, max(abs(have["box"][k] - want["box"][k]) for k in want["box"]))
    return {"decisions": f"{same}/{total}", "max_probability_diff": round(worst, 4), "max_box_edge_diff": round(edges, 4)}


def bench(model_dir: str, device: str, runs: int, reference: str | None, skip: frozenset = frozenset()) -> dict:
    start = time.perf_counter()
    pipe = D1Pipeline(model_dir, device)
    load = time.perf_counter() - start
    size = sum(f.stat().st_size for f in Path(model_dir).glob("openvino_*_model.bin")) / 2**30
    out = {"model": Path(model_dir).name, "size_gb": round(size, 2), "load_s": round(load, 1)}
    for name, requests in scenarios(pipe).items():
        if name in skip:
            out[name] = "skipped"
            continue
        seconds = timed(pipe, requests, runs)
        out[name] = f"{len(requests) / seconds:.1f} / s" if len(requests) > 1 else f"{seconds * 1000:.0f} ms"
    if reference:
        out.update(agreement(pipe, json.loads(Path(reference).read_text())))
    out["peak_memory_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 1)
    return out


def table(rows: list[dict]) -> str:
    keys = list(dict.fromkeys(k for r in rows for k in r))
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in rows]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("models", nargs="+", help="exported d1 folders")
    parser.add_argument("--device", default="CPU")
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--reference", default=None, help="a reference_answers_*.json to check agreement against")
    parser.add_argument("--json", type=Path, default=None, help="also write the results here")
    parser.add_argument("--skip", action="append", default=[], help="a scenario to leave out (repeatable)")
    args = parser.parse_args(argv)
    rows = [bench(m, args.device, args.runs, args.reference, frozenset(args.skip)) for m in args.models]
    print(table(rows))
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
