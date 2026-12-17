"""Fixed 30-case A/B/C evaluation and quality-gate utilities."""
from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path
import random
import statistics
import time
from typing import Any, Callable, Mapping, Sequence


VARIANTS = ("text_rag", "graph_ideas_rag", "dual_drive")
EXPECTED_CATEGORIES = {
    "known_mechanism_recipe": 10,
    "cross_paper_research_design": 10,
    "conflict_counterexample": 5,
    "no_answer_missing_conditions": 5,
}
REVIEW_DIMENSIONS = (
    "mechanism_reasonableness", "specific_novelty", "evidence_fidelity",
    "testability", "experimental_value",
)
BLIND_REVIEW_CATEGORIES = {
    "cross_paper_research_design", "conflict_counterexample", "no_answer_missing_conditions",
}


def load_research_cases(path: str | Path) -> list[dict[str, Any]]:
    cases = []
    seen = set()
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), 1):
        if not raw.strip() or raw.lstrip().startswith("#"):
            continue
        value = json.loads(raw)
        case_id = str(value.get("case_id") or "")
        if not case_id or not value.get("question") or not value.get("category"):
            raise ValueError(f"line {line_number}: case_id, category and question are required")
        if case_id in seen:
            raise ValueError(f"line {line_number}: duplicate case_id {case_id}")
        seen.add(case_id); cases.append(value)
    return cases


def validate_research_case_set(cases: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = Counter(str(case.get("category")) for case in cases)
    errors = []
    if len(cases) != 30:
        errors.append(f"expected 30 cases, found {len(cases)}")
    for category, expected in EXPECTED_CATEGORIES.items():
        if counts[category] != expected:
            errors.append(f"{category}: expected {expected}, found {counts[category]}")
    unknown = sorted(set(counts) - set(EXPECTED_CATEGORIES))
    if unknown:
        errors.append("unknown categories: " + ", ".join(unknown))
    return {"valid": not errors, "case_count": len(cases), "category_counts": dict(counts),
            "errors": errors, "variants": list(VARIANTS)}


def balanced_variant_orders(case_count: int, *, seed: int = 20261108) -> list[list[str]]:
    """Balanced random rotations avoid giving one variant every warm-cache run."""
    randomizer = random.Random(seed)
    base = list(VARIANTS)
    orders = []
    for index in range(case_count):
        rotation = index % len(base)
        order = base[rotation:] + base[:rotation]
        if (index // len(base)) % 2:
            order = list(reversed(order))
        orders.append(order)
    # Shuffle groups of three while preserving the balanced order multiset.
    groups = [orders[index:index + 3] for index in range(0, len(orders), 3)]
    randomizer.shuffle(groups)
    return [order for group in groups for order in group][:case_count]


def _usage(result: Mapping[str, Any]) -> dict[str, float]:
    state = result.get("research_state") or {}
    actions = state.get("actions") or []
    action_tokens = sum(sum(int(v or 0) for v in (row.get("token_usage") or {}).values()) for row in actions)
    return {
        "generation_calls": int(result.get("generation_calls") or 0),
        "action_tokens": action_tokens,
        "evidence_count": len(result.get("evidence") or (state.get("evidence") or {})),
        "effective_candidates": len((result.get("answer") or {}).get("proposals") or []),
        "no_gain_actions": sum(not row.get("effective_progress", False)
                               for row in (result.get("investigation") or {}).get("rounds") or []),
    }


def run_research_benchmark(
    cases: Sequence[Mapping[str, Any]],
    runner: Callable[[Mapping[str, Any], str, int], Mapping[str, Any]],
    *,
    seed: int = 20261108,
    existing_runs: Sequence[Mapping[str, Any]] = (),
    on_run: Callable[[Mapping[str, Any], Sequence[Mapping[str, Any]]], None] | None = None,
    max_new_runs: int | None = None,
) -> dict[str, Any]:
    validation = validate_research_case_set(cases)
    if not validation["valid"]:
        raise ValueError("; ".join(validation["errors"]))
    orders = balanced_variant_orders(len(cases), seed=seed)
    runs = [dict(row) for row in existing_runs]
    completed = {(str(row.get("case_id")), str(row.get("variant")))
                 for row in runs if row.get("status") == "complete"}
    new_runs = 0
    for case, order in zip(cases, orders):
        for position, variant in enumerate(order):
            if (str(case["case_id"]), variant) in completed:
                continue
            if max_new_runs is not None and new_runs >= max(0, int(max_new_runs)):
                return {"schema_version":"research-eval-run-v1", "seed":seed,
                        "case_validation":validation, "runs":runs, "complete":False}
            started = time.perf_counter()
            try:
                result = dict(runner(case, variant, position))
                status, error = "complete", ""
            except Exception as exc:
                result, status, error = {}, "error", f"{type(exc).__name__}: {exc}"
            row = {
                "case_id": case["case_id"], "category": case["category"],
                "variant": variant, "order_position": position,
                "cache_state": "cold_position" if position == 0 else "warm_position",
                "elapsed_seconds": round(time.perf_counter() - started, 3),
                "status": status, "error": error, "usage": _usage(result),
                "result": result,
            }
            runs.append(row)
            new_runs += 1
            if on_run is not None:
                on_run(row, runs)
    return {"schema_version":"research-eval-run-v1", "seed":seed,
            "case_validation":validation, "runs":runs,
            "complete":len({
                (str(row.get("case_id")), str(row.get("variant")))
                for row in runs if row.get("status") == "complete"
            }) >= len(cases) * len(VARIANTS)}


def _percentile(values: Sequence[float], fraction: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = min(len(ordered) - 1, max(0, round((len(ordered) - 1) * fraction)))
    return round(float(ordered[index]), 3)


def performance_summary(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    output = {}
    for variant in VARIANTS:
        rows = [row for row in runs if row.get("variant") == variant and row.get("status") == "complete"]
        elapsed = [float(row.get("elapsed_seconds") or 0) for row in rows]
        candidates = [int((row.get("usage") or {}).get("effective_candidates") or 0) for row in rows]
        output[variant] = {
            "completed": len(rows), "p50_seconds": _percentile(elapsed, .50),
            "p95_seconds": _percentile(elapsed, .95),
            "mean_effective_candidates": round(statistics.mean(candidates), 3) if candidates else None,
            "no_gain_actions": sum(int((row.get("usage") or {}).get("no_gain_actions") or 0) for row in rows),
            "mean_evidence_count": round(statistics.mean(
                int((row.get("usage") or {}).get("evidence_count") or 0) for row in rows
            ), 3) if rows else None,
        }
    return output


def _blind_option(result: Mapping[str, Any]) -> dict[str, Any]:
    answer = dict(result.get("answer") or {})
    state = dict(result.get("research_state") or {})
    evidence = []
    for row in (state.get("evidence") or {}).values():
        evidence.append({
            "evidence_ref_id":row.get("evidence_ref_id"), "doi":row.get("doi"),
            "document_id":row.get("document_id"), "chunk_id":row.get("chunk_id"),
            "experiment_scope":row.get("experiment_scope"),
            "sample_scope":row.get("sample_scope"),
            "protocol_fields":row.get("protocol_fields") or [],
            "text":str(row.get("text") or "")[:1600],
        })
    return {
        "answer_text":str(answer.get("text") or ""),
        "proposals":list(answer.get("proposals") or []),
        "global_status":dict(answer.get("global_status") or {}),
        "evidence":evidence,
        "unvisited_frontiers":((state.get("ledger") or {}).get("unvisited_frontiers") or []),
    }


def build_blind_review_packets(
    cases: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any]], *,
    seed: int = 20261108,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Build 20 anonymous B/C comparisons and a physically separate answer key."""
    by_key = {(str(row.get("case_id")), str(row.get("variant"))):row for row in runs
              if row.get("status") == "complete"}
    eligible = [case for case in cases if case.get("category") in BLIND_REVIEW_CATEGORIES]
    randomizer = random.Random(seed)
    packets = []
    answer_key = []
    for case in eligible:
        case_id = str(case["case_id"])
        b = by_key.get((case_id, "graph_ideas_rag"))
        c = by_key.get((case_id, "dual_drive"))
        if not b or not c:
            continue
        variants = ["graph_ideas_rag", "dual_drive"]
        randomizer.shuffle(variants)
        rows = {"graph_ideas_rag":b, "dual_drive":c}
        labels = {"A":variants[0], "B":variants[1]}
        packets.append({
            "schema_version":"research-blind-review-v1",
            "case_id":case_id, "category":case.get("category"),
            "question":case.get("question"), "expected_behavior":case.get("expected_behavior"),
            "options":{
                label:_blind_option((rows[variant].get("result") or {}))
                for label, variant in labels.items()
            },
            "scoring_dimensions":list(REVIEW_DIMENSIONS),
            "score_range":[0,4],
            "annotation_template":[
                {"option":"A", "scores":{dimension:None for dimension in REVIEW_DIMENSIONS}},
                {"option":"B", "scores":{dimension:None for dimension in REVIEW_DIMENSIONS}},
            ],
        })
        answer_key.append({"case_id":case_id, "A":labels["A"], "B":labels["B"]})
    return packets, answer_key


def decode_blind_annotations(
    annotations: Sequence[Mapping[str, Any]], answer_key: Sequence[Mapping[str, Any]],
) -> list[dict[str, Any]]:
    keys = {str(row.get("case_id")):dict(row) for row in answer_key}
    output = []
    for row in annotations:
        case_id = str(row.get("case_id") or "")
        option = str(row.get("option") or "").upper()
        variant = str(keys.get(case_id, {}).get(option) or "")
        if variant not in {"graph_ideas_rag", "dual_drive"}:
            output.append({"case_id":case_id, "variant":"invalid_blind_option",
                           "scores":dict(row.get("scores") or {})})
            continue
        output.append({"case_id":case_id, "variant":variant,
                       "scores":dict(row.get("scores") or {})})
    return output


def hard_regression_summary(
    cases: Sequence[Mapping[str, Any]], runs: Sequence[Mapping[str, Any]], *,
    original_regression_passed: bool,
) -> dict[str, Any]:
    by_key = {(row.get("case_id"), row.get("variant")): row for row in runs}
    expected_keys = {(case["case_id"], variant) for case in cases for variant in VARIANTS}
    benchmark_complete = all(by_key.get(key, {}).get("status") == "complete"
                             for key in expected_keys)
    source_failures = []
    generation_failures = []
    for key in sorted(expected_keys):
        result = by_key.get(key, {}).get("result") or {}
        state = result.get("research_state") or {}
        mismatches = state.get("source_mismatches") or []
        invalid_ids = (result.get("answer") or {}).get("invalid_source_ids") or []
        if mismatches or invalid_ids:
            source_failures.append({"case_id":key[0], "variant":key[1],
                                    "source_mismatch_count":len(mismatches),
                                    "invalid_source_ids":list(invalid_ids)})
        for stage in ("plan", "drafts", "critique", "answer"):
            stage_result = result.get(stage) or {}
            if isinstance(stage_result, Mapping) and stage_result.get("generation_failure"):
                generation_failures.append({
                    "case_id": key[0], "variant": key[1], "stage": stage,
                    "error": str(stage_result["generation_failure"]),
                })
    details = []
    for case in cases:
        if case.get("category") != "known_mechanism_recipe":
            continue
        run = by_key.get((case["case_id"], "dual_drive"), {})
        result = run.get("result") or {}
        state = result.get("research_state") or {}
        evidence = list((state.get("evidence") or {}).values())
        chunks = {row.get("chunk_id") for row in evidence}
        dois = {str(row.get("doi") or "").casefold() for row in evidence}
        required_chunks = set(case.get("required_evidence_ids") or [])
        required_dois = {str(value).casefold() for value in case.get("required_dois") or []}
        source_ok = not (state.get("source_mismatches") or [])
        invalid_ids = not ((result.get("answer") or {}).get("invalid_source_ids") or [])
        passed = (not required_chunks or required_chunks <= chunks) and (
            not required_dois or required_dois <= dois
        ) and source_ok and invalid_ids and run.get("status") == "complete"
        details.append({"case_id":case["case_id"], "passed":passed,
                        "missing_chunks":sorted(required_chunks - chunks),
                        "missing_dois":sorted(required_dois - dois),
                        "source_mismatch_count":len(state.get("source_mismatches") or [])})
    return {
        "known_recipe_all_passed": bool(details) and all(row["passed"] for row in details),
        "original_regression_passed": bool(original_regression_passed),
        "benchmark_complete": benchmark_complete,
        "source_mismatch_free": not source_failures,
        "source_failures": source_failures,
        "generation_failure_free": not generation_failures,
        "generation_failures": generation_failures,
        "details": details,
    }


def blind_review_summary(annotations: Sequence[Mapping[str, Any]], *,
                         expected_case_ids: Sequence[str] | None = None) -> dict[str, Any]:
    by_case = defaultdict(dict)
    invalid = []
    seen = set()
    expected = set(expected_case_ids) if expected_case_ids is not None else None
    for row in annotations:
        case_id = str(row.get("case_id") or "")
        variant = str(row.get("variant") or "")
        scores = row.get("scores") or {}
        key = (case_id, variant)
        if (not case_id or variant not in {"graph_ideas_rag", "dual_drive"}
                or (expected is not None and case_id not in expected)
                or key in seen or not isinstance(scores, Mapping)
                or any(type(scores.get(dimension)) is not int
                       or not 0 <= scores[dimension] <= 4 for dimension in REVIEW_DIMENSIONS)):
            invalid.append(case_id); continue
        seen.add(key)
        by_case[case_id][variant] = {
            key:scores[key] for key in REVIEW_DIMENSIONS
        }
    c_preferred = b_preferred = tied = 0
    fidelity_b = []; fidelity_c = []
    compared = []
    for case_id, variants in by_case.items():
        if not {"graph_ideas_rag", "dual_drive"} <= set(variants):
            continue
        b, c = variants["graph_ideas_rag"], variants["dual_drive"]
        total_b, total_c = sum(b.values()), sum(c.values())
        if total_c > total_b: c_preferred += 1
        elif total_b > total_c: b_preferred += 1
        else: tied += 1
        fidelity_b.append(b["evidence_fidelity"]); fidelity_c.append(c["evidence_fidelity"])
        compared.append(case_id)
    return {
        "compared_cases": len(compared), "case_ids": compared,
        "c_preferred": c_preferred, "c_behind": b_preferred, "tied": tied,
        "mean_evidence_fidelity_b": round(statistics.mean(fidelity_b), 3) if fidelity_b else None,
        "mean_evidence_fidelity_c": round(statistics.mean(fidelity_c), 3) if fidelity_c else None,
        "invalid_annotations": invalid,
    }


def quality_gate(hard: Mapping[str, Any], review: Mapping[str, Any]) -> dict[str, Any]:
    pending = int(review.get("compared_cases") or 0) < 20
    checks = {
        "benchmark_complete": bool(hard.get("benchmark_complete")),
        "valid_annotations": not review.get("invalid_annotations"),
        "known_recipe_all_passed": bool(hard.get("known_recipe_all_passed")),
        "original_regression_passed": bool(hard.get("original_regression_passed")),
        "source_mismatch_free": bool(hard.get("source_mismatch_free")),
        "generation_failure_free": bool(hard.get("generation_failure_free")),
        "c_preferred_at_least_12_of_20": int(review.get("c_preferred") or 0) >= 12,
        "c_behind_at_most_4_of_20": int(review.get("c_behind") or 0) <= 4,
        "evidence_fidelity_not_lower": (
            review.get("mean_evidence_fidelity_c") is not None
            and review.get("mean_evidence_fidelity_b") is not None
            and review["mean_evidence_fidelity_c"] >= review["mean_evidence_fidelity_b"]
        ),
    }
    passed = not pending and all(checks.values())
    return {
        "status":"pending_expert_review" if pending else ("passed" if passed else "failed"),
        "passed": passed, "checks": checks,
        "default_switch_allowed": passed,
        "note":"工程试运行门槛，不表示统计显著性或突破能力。",
    }
