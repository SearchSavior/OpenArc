"""Write the answers the d1 integration tests compare OpenArc's exported models against.

d1's own PyTorch code (the checkpoints' remote code, fp32, at the pinned revisions) answers the integration requests
below; each `reference_answers_<model>.json` holds the requests and their answers. This downloads the weights
(about 4 GB a model). Regenerate after a change of revision:

    uv run --with "transformers==5.20.0" python tests/data/d1/make_reference_answers.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent))
from make_golden import HERE, REVISIONS, SPEECH, file_of  # noqa: E402

TICKET = "I was charged twice and my parcel never arrived. Please refund one charge."
INVOICE = "ACME SA\nInvoice 2026-117\nTotal due: 1 234,50 EUR\nPay before 03/04/2026 (day/month/year)"
TEAM = {"type": "choice", "instructions": "Which team should handle this?",
        "criteria": {"billing": "Charges, refunds, invoices", "shipping": "Delivery and parcels",
                     "technical": "App or site faults"}}
TEXT_REQUESTS = [
    {"state": TICKET, "questions": {
        "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
        "team": TEAM,
        "topics": {"type": "choice", "multiple": True, "instructions": "Which topics does the message raise?",
                   "criteria": {"billing": "Payments and charges", "delivery": "Shipping and parcels",
                                "login": "Signing in to the account"}},
        "urgency": {"type": "score", "instructions": "How urgent is this ticket?", "criteria": ["low", "medium", "high"]}}},
    {"state": INVOICE, "questions": {
        "payee": {"type": "text", "instructions": "Who issued the invoice?"},
        "total": {"type": "number", "instructions": "How much is due?"},
        "due": {"type": "date", "instructions": "By when must it be paid?"},
        "vat": {"type": "number", "instructions": "How much VAT is charged?"}}},
    {"state": {"customer": {"name": "Rachel Kim", "phone": "415-555-0142"},
               "message": "My card was charged 29,99 € twice on 12/03/2026."},
     "questions": {"phone": {"type": "text", "instructions": "What is the customer's phone number?"},
                   "amount": {"type": "number", "instructions": "How much was charged?"},
                   "when": {"type": "date", "instructions": "When was the card charged?"}}},
    {"state": "Where is my parcel? It was due Monday.", "questions": {"team": TEAM}},
    {"state": "The app crashes when I open settings.", "questions": {"team": TEAM}},
]
PICTURE = {"state": None, "images": ["@shapes.png"], "questions": {
    "red": {"type": "number", "instructions": "How many red circles are there?", "range": [0, 10], "step": 1},
    "square": {"type": "box", "instructions": "Where is the blue square?"},
    "circles": {"type": "boxes", "instructions": "Every red circle."},
    "color": {"type": "choice", "instructions": "What color is the square?",
              "criteria": {"red": None, "green": None, "blue": None}}}}
VIDEO = {"state": None, "videos": [{"frames": [f"@moving_square_{i}.png" for i in range(8)], "fps": 4}], "questions": {
    "direction": {"type": "choice", "instructions": "Which way does the green square move?",
                  "criteria": {"left": "To the left", "right": "To the right", "still": "It does not move"}},
    "color": {"type": "choice", "instructions": "What color is the square?",
              "criteria": {"red": None, "green": None, "blue": None}}}}
BEEPS = {"beeps": {"type": "number", "instructions": "How many beeps are there?", "range": [0, 10], "step": 1},
         "speech": {"type": "noul", "instructions": "Does someone speak in the recording?"}}
AUDIO_REQUESTS = [
    {"state": None, "audio": ["@three_beeps.wav"], "questions": BEEPS},
    {"state": None, "audio": ["@../../" + SPEECH.name], "questions": BEEPS},
    {"state": TICKET, "images": ["@shapes.png"], "audio": ["@three_beeps.wav"], "questions": {
        "refund": {"type": "noul", "instructions": "Is the customer asking for a refund?"},
        "color": PICTURE["questions"]["color"]}},
    {"state": TICKET, "questions": {
        "spoken": {"type": "noul", "instructions": {"type": "input_audio",
                                                     "input_audio": {"data": "@../../" + SPEECH.name}}},
        "team": TEAM}},
]


def requests(audio: bool) -> list[dict]:
    return TEXT_REQUESTS + [PICTURE, VIDEO] + (AUDIO_REQUESTS if audio else [])


def reference_inputs(media_module, request: dict) -> tuple:
    Media = media_module.Media
    media = [Media("image", Image.open(file_of(x)).convert("RGB")) for x in request.get("images", [])]
    media += [Media("video", [Image.open(file_of(f)).convert("RGB") for f in v["frames"]], fps=v["fps"])
              for v in request.get("videos", [])]
    media += [Media("audio", str(file_of(x))) for x in request.get("audio", [])]
    questions = {}
    for name, q in request["questions"].items():
        if isinstance(q["instructions"], dict):
            q = {**q, "instructions": {"type": "audio", "path": str(file_of(q["instructions"]["input_audio"]["data"]))}}
        questions[name] = q
    return request["state"], questions, media


def main() -> None:
    from transformers import AutoModel

    for repo, revision in REVISIONS.items():
        model = AutoModel.from_pretrained(repo, revision=revision, trust_remote_code=True, dtype=torch.float32)
        media_module = sys.modules[type(model).__module__.rsplit(".", 1)[0] + ".media"]
        reqs = requests("Omni" in repo)
        answers = model.system_one_batch([reference_inputs(media_module, r) for r in reqs])
        name = repo.split("/")[1]
        (HERE / f"reference_answers_{name}.json").write_text(json.dumps(
            {"model": repo, "revision": revision, "dtype": "float32",
             "cases": [{"request": r, "response": a} for r, a in zip(reqs, answers)]}, ensure_ascii=False, indent=1))
        print(f"{name}: {len(reqs)} requests")
        del model


if __name__ == "__main__":
    main()
