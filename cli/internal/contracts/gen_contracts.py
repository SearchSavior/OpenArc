#!/usr/bin/env python3
"""Dump the pydantic request contracts to contracts.json for the Go CLI.

`openarc add` must not keep its own copy of the model-default fields: the
contracts under src/server/schemas/modeling/ are the single definition of what
a request - and therefore a model default - may contain. This script
introspects those contracts and writes one flag description per field, plus
the routing of each flag to the config.yaml block it lands in for every
model_type. The Go CLI embeds the result, so adding a field to a contract
makes it available on `openarc add` after `go generate ./...`.

The same field name can appear in more than one contract (`temperature` backs
both sampler_config for llm/vlm and qwen3_tts_config for Qwen3-TTS). One flag
is declared per field name; the destination is resolved after parsing, from
the chosen --model-type. A flag with no home for that model_type is rejected.

Run from anywhere:

    python cli/internal/contracts/gen_contracts.py         # write contracts.json
    python cli/internal/contracts/gen_contracts.py --check # exit 1 if stale

Needs only pydantic; no `uv sync` of the full project.
"""
from __future__ import annotations

import argparse
import enum
import json
import re
import sys
import types
from pathlib import Path
from typing import Any, Dict, List, Union, get_args, get_origin

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
OUTPUT = HERE / "contracts.json"

sys.path.insert(0, str(REPO_ROOT))

from pydantic import BaseModel  # noqa: E402

from src.server.schemas.modeling.config_blocks import (  # noqa: E402
    BLOCK_CONTRACTS,
    LOAD_CONFIG_FIELDS,
    QWEN3_TTS_PREFIX,
    REQUEST_ONLY_FIELDS,
    SAMPLER_BLOCK,
    SAMPLER_MODEL_TYPES,
    SHARED_TTS_BLOCK,
    model_block_name,
)
from src.server.schemas.modeling.contract_ovgenai_llm_and_vlm import (  # noqa: E402
    SchedulerConfigSchema,
)
from src.server.schemas.registration import (  # noqa: E402
    EngineType,
    ModelType,
    ToolCallParser,
)

SCHEDULER_DEST = "scheduler_config"

# Contract fields `openarc add` already exposes as dedicated load_config flags.
# They exist in OVGenAI_GenConfig as request-time overrides, but at add time
# speculative decoding is configured on load_config (ModelLoadConfig), so they
# are not re-declared as block flags and cannot land in sampler_config.
ADD_DECLARED_FIELDS = frozenset({"num_assistant_tokens", "assistant_confidence_threshold"})

DEST_CONTRACTS: Dict[str, type[BaseModel]] = {
    name: contract for name, (contract, _) in BLOCK_CONTRACTS.items()
}
DEST_CONTRACTS[SCHEDULER_DEST] = SchedulerConfigSchema

# --help/registry order: the request-default blocks grouped by model family,
# then scheduler.
GROUP_ORDER: List[str] = [
    SAMPLER_BLOCK,
    SHARED_TTS_BLOCK,
    "qwen3_tts_custom_voice_config",
    "qwen3_tts_voice_design_config",
    "qwen3_tts_voice_clone_config",
    "kokoro_config",
    "qwen3_asr_config",
    "diffusion_config",
    SCHEDULER_DEST,
]

_WHITESPACE = re.compile(r"\s+")


def _kind(annotation: Any) -> Dict[str, Any] | None:
    """Reduce an annotation to what a single CLI flag can carry.

    Optional[X] and X | None unwrap to X. dict fields become a JSON-object
    flag; lists and nested models cannot be one flag and return None.
    """
    origin = get_origin(annotation)
    if origin is Union or origin is types.UnionType:
        args = [a for a in get_args(annotation) if a is not type(None)]
        return _kind(args[0]) if len(args) == 1 else None
    if annotation is dict or origin is dict:
        return {"kind": "json"}
    if isinstance(annotation, type) and issubclass(annotation, enum.Enum):
        return {"kind": "enum", "choices": [m.value for m in annotation]}
    simple = {bool: "bool", int: "int", float: "float", str: "str"}
    if annotation in simple:
        return {"kind": simple[annotation]}
    return None


def exposed_fields(dest: str) -> List[str]:
    """Fields of a destination that become CLI flags, in contract order."""
    return [
        name
        for name in DEST_CONTRACTS[dest].model_fields
        if name not in REQUEST_ONLY_FIELDS
        and name not in LOAD_CONFIG_FIELDS
        and name not in ADD_DECLARED_FIELDS
    ]


def fields() -> List[Dict[str, Any]]:
    """Every CLI-exposed field, deduped by name in group order: a name shared
    by two contracts takes the first contract's type and description."""
    seen: Dict[str, Dict[str, Any]] = {}
    for dest in GROUP_ORDER:
        contract = DEST_CONTRACTS[dest]
        for name in exposed_fields(dest):
            if name in seen:
                continue
            info = contract.model_fields[name]
            kind = _kind(info.annotation)
            if kind is None:
                raise SystemExit(
                    f"Cannot expose contract field '{dest}.{name}' ({info.annotation!r}) "
                    "as a CLI flag. Teach gen_contracts.py to render it, or exclude it "
                    "via REQUEST_ONLY_FIELDS."
                )
            seen[name] = {
                "name": name,
                **kind,
                "help": _WHITESPACE.sub(" ", info.description or "").strip(),
            }
    return list(seen.values())


def group_label(dest: str) -> str:
    """Help panel title, naming the model types the key serves."""
    if dest == SAMPLER_BLOCK:
        return f"{dest}   ·   {', '.join(sorted(SAMPLER_MODEL_TYPES))}"
    if dest == SHARED_TTS_BLOCK:
        return f"{dest}   ·   {QWEN3_TTS_PREFIX}*"
    if dest == SCHEDULER_DEST:
        return f"{dest}   ·   all model types"
    required = BLOCK_CONTRACTS[dest][1]
    return f"{dest}   ·   {required}" if required else dest


def groups() -> List[Dict[str, Any]]:
    """One help panel per config.yaml key, listing every setting it accepts,
    so a field shared by two keys appears in both."""
    shared_tts = set(exposed_fields(SHARED_TTS_BLOCK))
    out = []
    for dest in GROUP_ORDER:
        names = exposed_fields(dest)
        if dest != SHARED_TTS_BLOCK and dest.startswith(QWEN3_TTS_PREFIX):
            # A Qwen3-TTS mode contract subclasses the shared TTS contract; the
            # shared panel already lists those, so show only the mode's extras.
            names = [n for n in names if n not in shared_tts]
        out.append({"dest": dest, "label": group_label(dest), "fields": names})
    return out


def allowed_destinations(model_type: str) -> List[str]:
    """Blocks a model_type may be configured with, in claim order. The shared
    Qwen3-TTS block claims the fields a mode contract inherits from it."""
    dests: List[str] = []
    if model_type in SAMPLER_MODEL_TYPES:
        dests.append(SAMPLER_BLOCK)
    if model_type.startswith(QWEN3_TTS_PREFIX):
        dests.append(SHARED_TTS_BLOCK)
    mode_block = model_block_name(model_type)
    if mode_block:
        dests.append(mode_block)
    dests.append(SCHEDULER_DEST)
    return dests


def routing() -> Dict[str, Dict[str, str]]:
    """model_type -> {field: destination block}."""
    table: Dict[str, Dict[str, str]] = {}
    for model_type in (m.value for m in ModelType):
        mapping: Dict[str, str] = {}
        for dest in allowed_destinations(model_type):
            for name in exposed_fields(dest):
                mapping.setdefault(name, dest)
        table[model_type] = mapping
    return table


def build() -> Dict[str, Any]:
    return {
        "_generated_by": "cli/internal/contracts/gen_contracts.py - do not edit by hand",
        "model_types": [m.value for m in ModelType],
        "engines": [e.value for e in EngineType],
        "tool_call_parsers": [p.value for p in ToolCallParser],
        "block_names": list(BLOCK_CONTRACTS),
        "fields": fields(),
        "groups": groups(),
        "routing": routing(),
    }


def render() -> str:
    return json.dumps(build(), indent=2, ensure_ascii=False) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="fail if contracts.json is stale")
    args = parser.parse_args()

    text = render()
    if args.check:
        current = OUTPUT.read_text(encoding="utf-8") if OUTPUT.exists() else ""
        if current != text:
            print(f"{OUTPUT} is stale; run: go generate ./... (in cli/)", file=sys.stderr)
            return 1
        return 0
    OUTPUT.write_text(text, encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
