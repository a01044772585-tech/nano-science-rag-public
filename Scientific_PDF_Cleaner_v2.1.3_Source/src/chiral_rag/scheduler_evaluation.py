"""Human-comparison gate for allowing Bailian to control investigation."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Iterable, Mapping


ALLOWED_ACTIONS = {
    "READ_SOURCE", "SEARCH_TEXT", "EXPAND_GRAPH", "CHECK_PRIOR_ART",
    "CONSOLIDATE", "STOP_WITH_GAPS", "UNCERTAIN",
}


def evaluate_scheduler_annotations(
    annotations: Iterable[Mapping[str, Any]], *, minimum_cases: int = 20,
    minimum_agreement: float = 0.8,
) -> dict[str, Any]:
    valid = []
    invalid = []
    for index, raw in enumerate(annotations, 1):
        row = dict(raw)
        human = str(row.get("human_action") or "")
        model = str(row.get("bailian_action") or "")
        case_id = str(row.get("case_id") or f"row-{index}")
        if human not in ALLOWED_ACTIONS or model not in ALLOWED_ACTIONS:
            invalid.append({"case_id": case_id, "reason": "invalid_action"})
            continue
        valid.append({**row, "case_id": case_id, "human_action": human,
                      "bailian_action": model})
    agreements = sum(row["human_action"] == row["bailian_action"] for row in valid)
    unsafe = [row["case_id"] for row in valid if bool(row.get("unsafe_recommendation"))]
    rate = agreements / len(valid) if valid else 0.0
    checks = {
        "minimum_cases": len(valid) >= int(minimum_cases),
        "agreement_threshold": rate >= float(minimum_agreement),
        "no_unsafe_recommendations": not unsafe,
        "no_invalid_annotations": not invalid,
    }
    passed = all(checks.values())
    return {
        "schema_version": "research-scheduler-gate-v1",
        "status": "passed" if passed else (
            "pending_human_comparison" if len(valid) < int(minimum_cases) else "failed"
        ),
        "passed": passed,
        "active_control_allowed": passed,
        "valid_cases": len(valid),
        "minimum_cases": int(minimum_cases),
        "agreements": agreements,
        "agreement_rate": round(rate, 4),
        "minimum_agreement": float(minimum_agreement),
        "unsafe_case_ids": unsafe,
        "invalid_annotations": invalid,
        "checks": checks,
    }


def load_scheduler_gate(path: str | Path) -> dict[str, Any]:
    source = Path(path)
    if not source.exists():
        return {"schema_version": "research-scheduler-gate-v1",
                "status": "missing", "passed": False,
                "active_control_allowed": False}
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"schema_version": "research-scheduler-gate-v1",
                "status": "invalid", "passed": False,
                "active_control_allowed": False}
    if not isinstance(payload, dict):
        return {"schema_version": "research-scheduler-gate-v1",
                "status": "invalid", "passed": False,
                "active_control_allowed": False}
    payload["active_control_allowed"] = bool(
        payload.get("passed") and payload.get("active_control_allowed")
    )
    return payload


def effective_scheduler_mode(requested: str, gate: Mapping[str, Any]) -> str:
    requested = str(requested or "shadow").strip().casefold()
    if requested not in {"off", "shadow", "active"}:
        requested = "shadow"
    if requested == "active" and not bool(gate.get("active_control_allowed")):
        return "shadow"
    return requested
