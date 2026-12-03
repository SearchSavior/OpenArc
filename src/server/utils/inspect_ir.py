"""OpenVINO IR op inspection backing POST /openarc/inspect-ir.

Returns plain data; presentation lives in the CLI.
"""
from __future__ import annotations

import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

import openvino as ov

EXCLUDED_NAME_PARTS = ("tokenizer", "detokenizer")


class InspectIRError(ValueError):
    """The path cannot be inspected (missing, wrong file type, no IR files)."""


def should_skip_xml(path: Path) -> bool:
    name = path.name.lower()
    return any(part in name for part in EXCLUDED_NAME_PARTS)


def find_xml_models(path: Path) -> List[Path]:
    path = path.expanduser()

    if path.is_file():
        if path.suffix.lower() != ".xml":
            raise InspectIRError(f"Expected an OpenVINO .xml file, got: {path}")
        return [] if should_skip_xml(path) else [path]

    if not path.is_dir():
        raise InspectIRError(f"Path does not exist: {path}")

    return [xml for xml in sorted(path.rglob("*.xml")) if not should_skip_xml(xml)]


def get_node_opset(node: object) -> str:
    try:
        type_info = node.get_type_info()  # type: ignore[attr-defined]
        for attr in ("version_id", "version", "name"):
            value = getattr(type_info, attr, None)
            if value:
                raw = str(value)
                match = re.search(r"opset\s*([0-9]+)", raw, flags=re.IGNORECASE)
                if match:
                    return match.group(1)
                if raw.isdigit():
                    return raw

        fallback = re.search(r"opset\s*([0-9]+)", str(type_info), flags=re.IGNORECASE)
        if fallback:
            return fallback.group(1)
    except Exception:
        pass
    return "unknown"


def parse_search_targets(search_targets: Optional[Iterable[str]]) -> List[str]:
    """Accept a list of targets, each of which may itself be comma delimited."""
    if not search_targets:
        return []
    parsed = [
        part.strip()
        for target in search_targets
        for part in str(target).split(",")
        if part.strip()
    ]
    if not parsed:
        raise InspectIRError("Search targets were provided, but none were valid after parsing.")
    return parsed


def _target_counts(counts: Counter[str], targets: Iterable[str]) -> List[Dict[str, Any]]:
    normalized = {op.lower(): count for op, count in counts.items()}
    return [
        {"target": t, "count": normalized.get(t.lower(), 0), "found": normalized.get(t.lower(), 0) > 0}
        for t in targets
    ]


def inspect_ir(path: Path, search_targets: Optional[Iterable[str]] = None) -> Dict[str, Any]:
    """Op types and counts for every non-tokenizer IR under ``path``."""
    path = path.expanduser()
    if path.is_dir() and not any(
        p.is_file() and p.name.lower().endswith("_model.xml") for p in path.rglob("*")
    ):
        raise InspectIRError(f"Path must contain at least one '*_model.xml' file: {path}")

    targets = parse_search_targets(search_targets)
    xml_models = find_xml_models(path)
    if not xml_models:
        skipped = ", ".join(EXCLUDED_NAME_PARTS)
        raise InspectIRError(
            f"No non-tokenizer .xml OpenVINO IR files found under: {path} (skipped: {skipped})"
        )

    core = ov.Core()
    aggregate: Counter[str] = Counter()
    models: List[Dict[str, Any]] = []
    for xml in xml_models:
        model = core.read_model(str(xml))
        ops = list(model.get_ops())
        counts: Counter[str] = Counter(op.get_type_name() for op in ops)
        opset_counts: Counter[tuple[str, str]] = Counter(
            (get_node_opset(op), op.get_type_name()) for op in ops
        )
        aggregate.update(counts)
        models.append(
            {
                "file": xml.name,
                "friendly_name": model.get_friendly_name(),
                "size_bytes": xml.stat().st_size,
                "total_ops": sum(counts.values()),
                "ops": [
                    {"opset": opset, "type": op_type, "count": count}
                    for (opset, op_type), count in sorted(opset_counts.items())
                ],
                "targets": _target_counts(counts, targets),
            }
        )

    return {
        "openvino_version": ov.__version__,
        "path": str(path),
        "files": [xml.name for xml in xml_models],
        "models": models,
        "aggregate_targets": _target_counts(aggregate, targets),
    }
