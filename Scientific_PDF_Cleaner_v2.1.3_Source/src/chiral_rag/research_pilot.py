"""Seven-case, single-variant scientific pilot utilities.

This is deliberately separate from the historical 30 x 3 comparison.  It is a
small, resumable expert-discussion pilot: one dual-drive answer per real
scientific problem, with every completed answer independently durable.
"""
from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
from typing import Any, Mapping, Sequence


PILOT_VARIANT = "dual_drive"
PILOT_CASE_COUNT = 7
PILOT_CATEGORY_COUNTS = {
    "synthesis_design": 4,
    "mechanism_discrimination": 2,
    "anomaly_diagnosis": 1,
}


def load_pilot_cases(path: str | Path) -> list[dict[str, Any]]:
    cases: list[dict[str, Any]] = []
    seen: set[str] = set()
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        value = json.loads(raw)
        case_id = str(value.get("case_id") or "")
        if not case_id or not value.get("category") or not value.get("question"):
            raise ValueError(f"line {line_number}: case_id, category and question are required")
        if case_id in seen:
            raise ValueError(f"line {line_number}: duplicate case_id {case_id}")
        seen.add(case_id)
        cases.append(value)
    return cases


def validate_pilot_cases(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(case.get("category") or "") for case in cases)
    errors: list[str] = []
    if len(cases) != PILOT_CASE_COUNT:
        errors.append(f"expected exactly {PILOT_CASE_COUNT} pilot cases, found {len(cases)}")
    for category, expected in PILOT_CATEGORY_COUNTS.items():
        if counts[category] != expected:
            errors.append(f"{category}: expected {expected}, found {counts[category]}")
    unknown = sorted(set(counts) - set(PILOT_CATEGORY_COUNTS))
    if unknown:
        errors.append("unknown categories: " + ", ".join(unknown))
    for case in cases:
        question = str(case.get("question") or "")
        if "doi" in question.casefold() or "10." in question:
            errors.append(f"{case.get('case_id')}: public question must not name a DOI")
    return {
        "valid": not errors,
        "case_count": len(cases),
        "category_counts": dict(counts),
        "variant": PILOT_VARIANT,
        "maximum_model_backed_requests": PILOT_CASE_COUNT,
        "errors": errors,
    }


def pilot_progress(cases: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    known = {str(case["case_id"]) for case in cases}
    completed = {
        str(row.get("case_id")) for row in runs
        if row.get("status") == "complete" and str(row.get("case_id")) in known
    }
    errors = [
        {"case_id": str(row.get("case_id") or ""), "error": str(row.get("error") or "")}
        for row in runs if row.get("status") == "error"
    ]
    remaining = [str(case["case_id"]) for case in cases if str(case["case_id"]) not in completed]
    return {
        "completed": len(completed),
        "attempted": len(runs),
        "errors": errors,
        "remaining": remaining,
        "complete": len(completed) == len(cases),
    }
