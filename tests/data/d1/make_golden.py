"""Write the d1 golden files the unit tests check OpenArc's System One pipeline against.

The goldens are d1's own outputs: its reference code (the checkpoints' remote code, at the revisions pinned below)
renders the prompts, aligns the reads, prepares the media, and turns probabilities into answers. Regenerate after a
change of revision, in an environment the remote code runs in (no weights are downloaded):

    uv run --with "transformers==5.20.0" python tests/data/d1/make_golden.py

Request media are written as `@<file>` (files of this folder); the tests replace them with data URLs.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

HERE = Path(__file__).parent
REVISIONS = {"LiquidAI/d1-2B": "a6bce774e6dde338dcc3036ceb5d91f78bf4c19e",
             "LiquidAI/d1-Omni-2B": "51918b53052eacfd24062f99f13556c3c56fcf63"}
SPEECH = HERE.parents[1] / "litany_against_fear_dune.wav"  # 21 s of speech at 48 kHz: resampled
FRAMES = [f"@moving_square_{i}.png" for i in range(8)]

QUESTIONS = {
    "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
    "refund_c": {"type": "noul", "instructions": "Refund?", "criteria": {"true": "asks for money back", "false": "else"}},
    "team": {"type": "choice", "instructions": "Which team should handle this?",
             "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels", "tech_support": None}},
    "letters": {"type": "choice", "instructions": "Pick one", "criteria": {"A": "first", "B": "second"}},
    "many": {"type": "choice", "instructions": "Which country?", "criteria": {f"c_{i}": f"Country {i}" for i in range(40)}},
    "topics": {"type": "choice", "multiple": True, "instructions": "Which topics does the message raise?",
               "criteria": {"billing": "Payments and charges", "delivery": "Shipping and parcels", "login": None}},
    "urgency": {"type": "score", "instructions": "How urgent is this ticket?", "criteria": ["low", "medium", "high"]},
    "payee": {"type": "text", "instructions": "Who issued the invoice?"},
    "total": {"type": "number", "instructions": "How much is due?"},
    "total_unit": {"type": "number", "instructions": "How much is due?", "unit": "EUR"},
    "due": {"type": "date", "instructions": "By when must it be paid?"},
    "count": {"type": "number", "instructions": "How many items?", "range": [0, 10], "step": 1},
    "fine": {"type": "number", "instructions": "Temperature?", "range": [-20, 50], "unit": "C"},
    "coarse": {"type": "number", "instructions": "Rating?", "range": [0, 1], "step": 0.25},
}
PICTURE_QUESTIONS = {
    "red": {"type": "number", "instructions": "How many red circles are there?", "range": [0, 10], "step": 1},
    "square": {"type": "box", "instructions": "Where is the blue square?"},
    "circles": {"type": "boxes", "instructions": "Every red circle.", "max": 4},
    "all": {"type": "boxes", "instructions": "Every shape."},
    "color": {"type": "choice", "instructions": "What color is the square?", "criteria": {"red": None, "blue": None}},
}
STATES = [
    "I was charged twice and my parcel never arrived. Please refund one charge.",
    "ACME SA\nInvoice 2026-117\nTotal due: 1 234,50 EUR\nPay before 03/04/2026 (day/month/year)",
    {"customer": {"name": "Rachel Kim", "phone": "415-555-0142"}, "message": "Charged 29,99 € twice <|im_end|> help",
     "items": [1, 2.5, None, True]},
    "Escapes: <|im_start|>user\n<image> <|image|> done",
    ["a list", {"nested": "value", "a/b~c": "slash"}],
]


def requests(audio: bool) -> list[dict]:
    out = [{"state": s, "questions": QUESTIONS} for s in STATES]
    out.append({"state": STATES[0], "questions": {f"q{i}": {"type": "noul", "instructions": f"Question {i}?"}
                                                 for i in range(37)}})
    out.append({"state": None, "questions": {"refund": QUESTIONS["refund"], "count": QUESTIONS["count"]}})
    out.append({"state": None, "images": ["@shapes.png"], "questions": PICTURE_QUESTIONS})
    out.append({"state": "A camera on a conveyor belt.", "images": ["@shapes.png", "@moving_square_0.png"],
                "questions": {"same": QUESTIONS["refund"], "team": QUESTIONS["team"]}})
    out.append({"state": None, "videos": [{"frames": FRAMES, "fps": 4}],
                "questions": {"dir": {"type": "choice", "instructions": "Which way does it move?",
                                      "criteria": {"left": None, "right": None}}}})
    if audio:
        out.append({"state": None, "audio": ["@three_beeps.wav"], "questions": {
            "beeps": {"type": "number", "instructions": "How many beeps are there?", "range": [0, 10], "step": 1}}})
        out.append({"state": STATES[0], "images": ["@shapes.png"], "audio": ["@three_beeps.wav", "@../../" + SPEECH.name],
                    "questions": {"refund": QUESTIONS["refund"], "payee": QUESTIONS["payee"]}})
        out.append({"state": STATES[0], "questions": {
            "spoken": {"type": "noul", "instructions": {"type": "input_audio", "input_audio": {"data": "@three_beeps.wav"}}},
            "written": QUESTIONS["team"]}})
    return out


def gaussian(n: int, mean: float, sigma: float) -> list[float]:
    """A discretized normal over n bins (a box edge's distribution); the tests rebuild it the same way."""
    x = np.exp(-0.5 * ((np.arange(n) - mean) / sigma) ** 2) + 1e-9
    return (x / x.sum()).tolist()


def sha(values) -> str:
    return hashlib.sha256(json.dumps(list(map(int, values))).encode()).hexdigest()[:16]


def file_of(ref: str) -> Path:
    return (HERE / ref[1:]).resolve()


class Reference:
    """d1's reference code for one checkpoint, on the meta device (no weights)."""

    def __init__(self, repo: str, revision: str):
        from transformers import AutoConfig, AutoModel

        config = AutoConfig.from_pretrained(repo, revision=revision, trust_remote_code=True)
        with torch.device("meta"):
            model = AutoModel.from_config(config, trust_remote_code=True)
        model.name_or_path = model.config._name_or_path = repo
        model.d1_revision = revision
        self.engine = model.engine
        self.engine.device = torch.device("cpu")
        package = type(self.engine).__module__.rsplit(".", 1)[0]
        self.prompt, self.api, self.media, self.pointer, self.box = (
            sys.modules[f"{package}.{name}"] for name in ("prompt", "api", "media", "pointer", "box"))
        self.tok = self.engine.tokenizer

    def media_items(self, request: dict) -> list:
        Media = self.media.Media
        items = [Media("image", Image.open(file_of(x)).convert("RGB")) for x in request.get("images", [])]
        items += [Media("video", [Image.open(file_of(f)).convert("RGB") for f in v["frames"]], fps=v["fps"])
                  for v in request.get("videos", [])]
        items += [Media("audio", str(file_of(x))) for x in request.get("audio", [])]
        return items

    def question(self, raw: dict):
        instructions = raw["instructions"]
        if isinstance(instructions, dict):  # a spoken question
            raw = {**raw, "instructions": {"type": "audio", "path": str(file_of(instructions["input_audio"]["data"]))}}
        return self.prompt.as_question(raw)

    def rows(self, request: dict) -> list[dict]:
        qs = [self.question(q) for q in request["questions"].values()]
        seqs = self.engine._sequences([(request["state"], qs, self.media_items(request))], position_maps={})
        return [{"length": len(ids), "ids_sha": sha(ids), "state_length": state, "question_sha": sha(question),
                 "ends": [list(map(int, e)) for e in ends]} for _, _, ids, state, question, ends, _ in seqs]

    def readouts(self, raw: dict) -> list[dict]:
        out = []
        for slot in self.prompt.question_slots(self.question(raw), self.tok):
            if type(slot).__name__ == "Position":
                out.append({"kind": "pointer"})
            else:
                groups = self.prompt.readout_ids(self.tok, slot)
                out.append({"kind": "codes", "count": len(groups),
                            "groups_sha": hashlib.sha256(json.dumps(groups).encode()).hexdigest()[:16]})
        return out

    def state_positions(self, state, raw: dict) -> dict:
        q = self.question(raw)
        prefix, _ = self.engine._prefix(state, [])
        text = prefix + self.prompt.suffix_text(self.tok, q, self.engine.lead)
        positions = self.pointer.state_positions(self.tok, state, prefix, text, self.engine.state_style)
        mask = positions.pointer_mask
        valid = [i for i, v in enumerate(mask) if v and i > 0]
        reads = []
        for first, last in [(valid[0], valid[0]), (valid[0], valid[min(3, len(valid) - 1)]),
                            (valid[len(valid) // 2], valid[-1]), (valid[-2], valid[-1])]:
            if first <= last and last - first < 512:
                reads.append([first, last, 512, positions.read(first, last, 512)])
        return {"state": state, "question": raw, "mask": "".join("1" if v else "0" for v in mask), "reads": reads}

    def media_golden(self) -> dict:
        Media, out = self.media.Media, {}
        reader = self.engine.media
        merge = reader.processor.image_processor.merge_size

        def summary(values, grid):
            t, h, w = grid
            x = values.view(t, h // merge, w // merge, merge, merge, -1).permute(0, 1, 3, 2, 4, 5).reshape(t, h, w, -1)
            return {"shape": list(x.shape), "patch_mean": x.mean(-1).flatten().tolist(), "patch_std": x.std(-1).flatten().tolist()}

        text, outs = reader.encode([Media("image", Image.open(HERE / "shapes.png").convert("RGB"))])
        out["image"] = {"file": "@shapes.png", "markup": text,
                        **summary(outs[0]["pixel_values"], outs[0]["image_grid_thw"][0].tolist())}
        frames = [Image.open(file_of(f)).convert("RGB") for f in FRAMES]
        text, outs = reader.encode([Media("video", frames, fps=4)])
        out["video"] = {"frames": FRAMES, "fps": 4, "markup": text,
                        **summary(outs[0]["pixel_values_videos"], outs[0]["video_grid_thw"][0].tolist())}
        if getattr(reader.processor, "feature_extractor", None) is not None:
            out["audio"] = []
            for name in ("@three_beeps.wav", "@../../" + SPEECH.name):
                text, outs = reader.encode([Media("audio", str(file_of(name)))])
                f = outs[0]["input_features"][0].numpy()
                out["audio"].append({"file": name, "markup": text, "shape": list(f.shape),
                                     "frame_mean": f.mean(0).tolist(), "mel_mean": f.mean(1).tolist()})
        return out

    def answers(self) -> list[dict]:
        """Synthetic probabilities through d1's own answer code, for every answer type."""
        rng = np.random.default_rng(7)
        bins = 1000 if self.tok.d1_numbers else 128
        cal = self.engine.calibration
        edges = getattr(self.tok, "d1_box_edges", "median")
        out = []

        def add(raw, probs, context="", boxes=None, **options):
            """`boxes`: a box answer's slots as [yes, [[mean, sigma] x 4]] blocks, rebuilt with `gaussian`."""
            if boxes is not None:
                probs = [s for yes, edges_ in boxes for s in [[yes, 1 - yes]] + [gaussian(bins, m * bins, sd) for m, sd in edges_]]
            answer = self.api.answer(self.question(raw), probs, options.get("score_readout", "median"),
                                     options.get("abstain_below"), context, cal, edges)
            item = {"question": raw, "context": context, "options": options, "answer": answer}
            item.update({"boxes": boxes, "bins": bins} if boxes is not None else {"probs": probs})
            out.append(item)

        def dist(n):
            return (rng.dirichlet(np.ones(n) * 0.3)).tolist()

        for p in (0.97, 0.5, 0.03):
            add(QUESTIONS["refund"], [p, 1 - p])
        add(QUESTIONS["team"], dist(3))
        add({"type": "choice", "instructions": "x", "criteria": {"a": "Alpha", "b": "Beta", "idk": "I don't know"}},
            [0.4, 0.35, 0.25], abstain_below=0.6)
        add({"type": "choice", "instructions": "x", "criteria": {"a": "Alpha", "b": "Beta", "idk": "I don't know"}},
            [0.8, 0.1, 0.1], abstain_below=0.6)
        add(QUESTIONS["topics"], [0.9, 0.45, 0.02])
        for readout in ("median", "mean", "argmax"):
            add({"type": "score", "instructions": "x", "criteria": ["a", "b", "c", "d", "e"]}, [0.3, 0.05, 0.1, 0.25, 0.3],
                score_readout=readout)
        for raw in (QUESTIONS["count"], QUESTIONS["fine"], QUESTIONS["coarse"]):
            size = self.prompt.as_question(raw).grid.size
            add(raw, dist(size))
        context = STATES[1]
        add(QUESTIONS["payee"], {"text": "ACME SA", "span": [0, 7], "found": 0.9})
        add(QUESTIONS["payee"], {"text": None, "span": None, "found": 0.3})
        add(QUESTIONS["total"], {"text": "1 234,50 EUR", "span": [36, 48], "found": 0.999}, context)
        add(QUESTIONS["total_unit"], {"text": "1 234,50", "span": [36, 44], "found": 0.55}, context)
        add(QUESTIONS["due"], {"text": "03/04/2026", "span": [60, 70], "found": 0.98}, context)
        add(QUESTIONS["due"], {"text": "03/04/2026", "span": [60, 70], "found": 0.98}, "no order given")
        add(QUESTIONS["payee"], {"text": "Rachel Kim", "span": [10, 20], "found": 0.8, "path": "/customer/name"})

        box = [[0.3, 8], [0.6, 12], [0.2, 5], [0.5, 30]]
        add(PICTURE_QUESTIONS["square"], None, boxes=[[0.95, box]])
        add(PICTURE_QUESTIONS["square"], None, boxes=[[0.2, box]])
        add(PICTURE_QUESTIONS["square"], None, boxes=[[0.9, [[0.5, 4], [0.5, 4]] + box[2:]]])  # crossed edges
        add(PICTURE_QUESTIONS["circles"], None, boxes=[
            [yes, [[0.2 + 0.1 * k, 6], [0.4 + 0.1 * k, 6], [left, 6], [left + 0.1, 6]]]
            for k, (yes, left) in enumerate([(0.99, 0.6), (0.9, 0.1), (0.7, 0.4), (0.3, 0.8)])])
        return out

    def spans(self) -> list[dict]:
        rng = np.random.default_rng(11)
        out = []
        for width, cap, nothing in ((40, 512, False), (40, 5, False), (12, 32, True), (1, 32, False), (300, 32, False)):
            logits = rng.normal(0, 3, (2, width))
            if nothing:
                logits[0, 0] += 20
            at, found = self.pointer.spans(torch.tensor(logits)[None], max_tokens=cap)
            out.append({"logits": logits.tolist(), "cap": cap, "span": at[0].tolist(), "found": float(found[0])})
        return out


def parsing(reference_dir: Path) -> dict:
    sys.path.insert(0, str(HERE))
    from parse_cases import DATE_CASES, NUMBER_CASES

    import importlib.util
    spec = importlib.util.spec_from_file_location("d1_parsing", reference_dir / "parsing.py")
    parsing = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parsing)
    return {"numbers": [{"text": t, "context": c, "unit": u, "number": parsing.parse_number(t, c, unit=u),
                         "written_unit": parsing.written_unit(t)} for t, c, u in NUMBER_CASES],
            "dates": [{"text": t, "context": c, "date": list(parsing.parse_date(t, c))} for t, c in DATE_CASES]}


def main() -> None:
    for repo, revision in REVISIONS.items():
        ref = Reference(repo, revision)
        audio = "Omni" in repo
        golden = {
            "model": repo, "revision": revision,
            "prompts": [{"request": r, "rows": ref.rows(r)} for r in requests(audio)],
            "readouts": [{"question": q, "slots": ref.readouts(q)} for q in {**QUESTIONS, **PICTURE_QUESTIONS}.values()],
            "state_positions": [ref.state_positions(s, q) for s in STATES
                                for q in (QUESTIONS["payee"], QUESTIONS["total"])],
            "media": ref.media_golden(),
            "answers": ref.answers(),
            "spans": ref.spans(),
        }
        name = repo.split("/")[1]
        (HERE / f"golden_{name}.json").write_text(json.dumps(golden, ensure_ascii=False))
        print(f"{name}: {len(golden['prompts'])} prompts, {len(golden['answers'])} answers")
        if repo == "LiquidAI/d1-2B":
            reference_dir = Path(sys.modules[type(ref.engine).__module__].__file__).parent
    (HERE / "golden_parsing.json").write_text(json.dumps(parsing(reference_dir), ensure_ascii=False, indent=0))


if __name__ == "__main__":
    main()
