"""Adapt already generated research answers to the ordinary answer history."""
from __future__ import annotations

from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json


def research_history_fields(result: dict, *, elapsed_seconds=None, evaluation=None, imported=False):
    state = result.get("research_state") or {}
    run = state.get("run") or {}
    request_id = str(result.get("request_id") or run.get("request_id") or "")
    if not request_id:
        request_id = hashlib.sha256(json.dumps(result, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    failures = [
        {"stage": stage, "error": str(result[stage]["generation_failure"])}
        for stage in ("plan", "drafts", "critique", "answer")
        if isinstance(result.get(stage), dict) and result[stage].get("generation_failure")
    ]
    answer = deepcopy(result.get("answer") or {})
    degraded = bool(failures) or (answer.get("global_status") or {}).get("generation") == "degraded_structured_render"
    answer["output_status"] = "research_degraded" if degraded else "research_complete"
    # Answer delivery is not a successful scientific review.
    answer["released"] = bool(result.get("released", True))
    answer["generation_failures"] = failures
    if elapsed_seconds is not None:
        answer["performance"] = {"total_ms": round(float(elapsed_seconds) * 1000, 3)}
    # Persist all scientific state, including complete evidence and action logs.
    # The answer and UI evidence are stored at the record's top level already.
    research = deepcopy({key: value for key, value in result.items()
                         if key not in {"answer", "evidence", "history_id"}})
    research["generation_failures"] = failures
    metadata = {
        "id": "research_" + request_id,
        "pipeline": "文本 RAG + 图谱双驱发现 + LLM 假说/批评 + 百炼有界调查与评价",
        "research": research,
    }
    if run.get("updated_at") or run.get("created_at"):
        metadata["created_at"] = run.get("updated_at") or run["created_at"]
    if evaluation:
        metadata["evaluation"] = deepcopy(evaluation)
    if imported:
        fingerprint = (evaluation or {}).get("source_fingerprint") or {}
        metadata["runtime"] = {
            "version": (run.get("versions") or {}).get("runtime"),
            "provenance": "imported_saved_research_run",
            "evaluation_fingerprint": fingerprint.get("digest"),
            "imported_at": datetime.now(timezone.utc).isoformat(),
        }
    return answer, metadata
