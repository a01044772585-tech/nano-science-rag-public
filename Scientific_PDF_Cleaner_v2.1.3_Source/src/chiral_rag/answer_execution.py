"""Bounded answer work and request-level timing, without additional LLM calls."""
from __future__ import annotations

import threading
import time
from concurrent.futures import ThreadPoolExecutor


class RequestTimings:
    def __init__(self):
        self.started = time.perf_counter()
        self.stages = []
        self.lock = threading.Lock()

    def call(self, stage, function, *args, **kwargs):
        start = time.perf_counter()
        status = "ok"
        try:
            return function(*args, **kwargs)
        except Exception:
            status = "error"
            raise
        finally:
            with self.lock:
                self.stages.append({"stage": stage, "status": status,
                                    "start_ms": round((start - self.started) * 1000, 2),
                                    "duration_ms": round((time.perf_counter() - start) * 1000, 2)})

    def summary(self):
        return {"total_ms": round((time.perf_counter() - self.started) * 1000, 2),
                "stages": sorted(self.stages, key=lambda value: value["start_ms"]),
                "note": "wall-clock stages; parallel stage durations overlap; LLM time includes network and provider latency"}


def review_pair(grounding_fn, correctness_fn=None):
    """Both reviewers see the same immutable candidate and need not wait for each other."""
    if correctness_fn is None:
        return grounding_fn(), None
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="answer-review") as pool:
        grounding = pool.submit(grounding_fn)
        correctness = pool.submit(correctness_fn)
        return grounding.result(), correctness.result()


def query_key(query):
    return " ".join(str(query or "").casefold().split())


def repair_action(question, grounding, correctness, attempted_queries, generation=None):
    """A failed confidence/completeness gate alone is not a reason to rerun a model."""
    unsupported = [item for item in grounding.get("claims") or []
                   if item.get("verdict") in {"unsupported", "conflicting"}]
    incorrect = correctness.get("verdict") == "incorrect"
    proposed = [item.get("repair_query") for item in unsupported]
    proposed.extend(grounding.get("repair_queries") or [])
    if correctness.get("verdict") in {"incorrect", "uncertain"}:
        proposed.append(correctness.get("repair_query"))
    queries = []
    seen = {query_key(value) for value in attempted_queries} | {query_key(question)}
    for value in proposed:
        key = query_key(value)
        if key and key not in seen:
            seen.add(key)
            queries.append(str(value).strip())
    schema_errors = list(((generation or {}).get("structured_response") or {}).get("validation_errors") or [])
    structural_failure = bool(schema_errors)
    return {"queries": queries[:2], "regenerate_from_feedback": bool(unsupported or incorrect or structural_failure),
            "reason": "answer_schema_error" if structural_failure else "actionable_evidence_or_answer_error" if queries or unsupported or incorrect
                      else "no_actionable_repair"}
