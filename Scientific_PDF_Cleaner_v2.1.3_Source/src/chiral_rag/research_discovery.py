"""Parallel text/graph discovery and lossless merge into :mod:`research_state`.

The two discovery lanes are peers.  Neither lane is allowed to filter the other
and a result does not need to appear in both lanes to enter ResearchState.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Mapping, Sequence

from .graph_read_contract import classify_relation
from .research_state import RelationKind, RelationStep, ResearchState


GRAPH_OPERATORS = {
    "target_backchain": "target property reverse design controllable variable prerequisite",
    "cross_paper_bridge": "mechanism bridge intermediate relation across papers",
    "mechanism_analogy": "analogous mechanism transferable control module boundary",
    "conflict_comparison": "conflicting observation opposite trend condition difference counterexample",
}


def build_text_subquestions(question: str, plan: Mapping[str, Any]) -> list[dict[str, str]]:
    """Return at most four purpose-separated text discovery questions."""
    supplied = []
    for raw in plan.get("text_subquestions") or plan.get("subquestions") or []:
        if not isinstance(raw, Mapping):
            continue
        query = str(raw.get("query") or raw.get("question") or "").strip()
        if query:
            supplied.append({"purpose": str(raw.get("purpose") or "baseline"), "query": query})
    lanes = {str(row.get("lane")): str(row.get("query") or "").strip()
             for row in plan.get("retrieval_lanes") or [] if isinstance(row, Mapping)}
    desired = [
        ("baseline", lanes.get("direct") or question),
        ("mechanism", lanes.get("conceptual_bridge") or f"{question} mechanism causal explanation"),
        ("anomaly_counterexample", f"{question} anomaly failure limitation counterexample conflicting result"),
        ("transfer", lanes.get("analogical") or f"{question} analogous system transferable mechanism boundary"),
    ]
    output = []
    seen = set()
    # Explicit purpose-matched planner output wins; deterministic fallbacks fill
    # only genuinely missing discovery angles.
    for purpose, fallback in desired:
        candidate = next((row for row in supplied if row["purpose"] == purpose), None)
        query = str((candidate or {}).get("query") or fallback).strip()
        key = query.casefold()
        if query and key not in seen:
            seen.add(key); output.append({"id": f"T{len(output)+1}", "purpose": purpose, "query": query})
    for row in supplied:
        key = row["query"].casefold()
        if key not in seen and len(output) < 4:
            seen.add(key); output.append({"id": f"T{len(output)+1}", **row})
    return output[:4]


def discover_text_subquestions(
    subquestions: Sequence[Mapping[str, str]],
    retrieve: Callable[[str, int], Mapping[str, Any]],
    *,
    reranked_per_question: int = 60,
    max_pairs: int = 240,
) -> dict[str, Any]:
    """Run purpose-specific retrieval while preserving preselection audits."""
    merged: dict[str, dict[str, Any]] = {}
    reports = []
    pair_budget = max(0, int(max_pairs))
    for raw in list(subquestions)[:4]:
        if pair_budget <= 0:
            break
        query = str(raw.get("query") or "").strip()
        purpose = str(raw.get("purpose") or "unspecified")
        limit = min(max(1, int(reranked_per_question)), pair_budget)
        report = dict(retrieve(query, limit))
        reports.append({
            "id": raw.get("id"), "purpose": purpose, "query": query,
            "candidate_counts": report.get("candidate_counts") or {},
            "retrieval_trace": report.get("retrieval_trace") or {},
        })
        for hit in report.get("results") or []:
            chunk_id = str(hit.get("chunk_id") or "")
            if not chunk_id:
                continue
            if chunk_id not in merged:
                merged[chunk_id] = dict(hit)
                merged[chunk_id]["discovery_purposes"] = []
                merged[chunk_id]["query_provenance"] = list(hit.get("query_provenance") or [])
            if purpose not in merged[chunk_id]["discovery_purposes"]:
                merged[chunk_id]["discovery_purposes"].append(purpose)
            marker = {"query": query, "purpose": purpose, "lane": "text_research"}
            if marker not in merged[chunk_id]["query_provenance"]:
                merged[chunk_id]["query_provenance"].append(marker)
        pair_budget -= limit
    return {
        "results": list(merged.values()),
        "subquestion_reports": reports,
        "executed_queries": [row["query"] for row in reports],
        "rerank_pair_budget": max_pairs,
        "unspent_rerank_pairs": pair_budget,
        "policy": "purpose-specific rerank; semantic similarity is not novelty scoring",
    }


def build_graph_tasks(question: str, plan: Mapping[str, Any]) -> list[dict[str, str]]:
    supplied = {str(row.get("operator") or ""): str(row.get("query") or "").strip()
                for row in plan.get("graph_tasks") or [] if isinstance(row, Mapping)}
    conceptual = " ".join(str(value) for value in plan.get("controllable_variables") or [])
    return [{
        "operator": operator,
        "query": supplied.get(operator) or f"{question} {conceptual} {suffix}".strip(),
    } for operator, suffix in GRAPH_OPERATORS.items()]


def discover_graph_operators(
    question: str,
    plan: Mapping[str, Any],
    rag_db,
    *,
    graph_root=None,
    doi: str = "",
    max_scientific_depth: int = 2,
    max_paths_per_operator: int = 12,
    max_visited_total: int = 1500,
    artifact_cache=None,
) -> dict[str, Any]:
    """Execute four bounded graph operators through the versioned read adapter."""
    from .graph_bridge import GRAPH_ROOT, graph_context
    root = graph_root or GRAPH_ROOT
    tasks = build_graph_tasks(question, plan)
    per_operator_visited = max(1, max_visited_total // max(1, len(tasks)))
    merged: dict[str, dict[str, Any]] = {}
    operator_reports = []
    remaining_paths = max_paths_per_operator * len(tasks)
    for task in tasks:
        if remaining_paths <= 0:
            break
        result = graph_context(
            task["query"], rag_db, doi=doi, max_hops=max_scientific_depth,
            max_chunks=min(max_paths_per_operator, remaining_paths),
            max_visited=per_operator_visited, graph_root=root,
            artifact_cache=artifact_cache,
            operator=task["operator"],
        )
        trace = dict(result.get("graph_context") or {})
        trace["operator"] = task["operator"]
        trace["query"] = task["query"]
        operator_reports.append(trace)
        for hit in result.get("results") or []:
            chunk_id = str(hit.get("chunk_id") or "")
            if not chunk_id:
                continue
            current = merged.setdefault(chunk_id, dict(hit))
            current.setdefault("graph_operators", [])
            if task["operator"] not in current["graph_operators"]:
                current["graph_operators"].append(task["operator"])
            current.setdefault("graph_provenance", [])
            for provenance in hit.get("graph_provenance") or []:
                tagged = {**provenance, "operator": task["operator"]}
                if tagged not in current["graph_provenance"]:
                    current["graph_provenance"].append(tagged)
        remaining_paths -= len(trace.get("paths") or [])
    return {
        "results": list(merged.values()),
        "graph_context": {
            "status": _aggregate_graph_status(operator_reports),
            "operators": operator_reports,
            "unvisited_frontier": [item for row in operator_reports for item in row.get("unvisited_frontier") or []],
            "max_scientific_depth": max_scientific_depth,
            "max_visited_total": max_visited_total,
            "remaining_path_budget": remaining_paths,
            "unexplored_notice": "预算上限内完成的图谱范围；不表示已经查全。",
        },
    }


_FAILED_LANE_STATUSES = {"fallback", "failed", "error", "stale", "unavailable"}


def _aggregate_graph_status(reports: Sequence[Mapping[str, Any]]) -> str:
    failed = sum(row.get("status") in _FAILED_LANE_STATUSES for row in reports)
    if reports and failed == len(reports):
        return "fallback"
    if failed or any(row.get("status") == "partial" for row in reports):
        return "partial"
    return "ok" if any(row.get("status") in {"ok", "merged"} for row in reports) else "no_current_evidence"


@dataclass
class LaneResult:
    lane: str
    status: str
    payload: Any = None
    error: str = ""
    elapsed_ms: float = 0.0
    added_evidence: int = 0
    added_paths: int = 0
    unique_evidence: int = 0
    duplicate_evidence: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class DiscoveryReport:
    lanes: dict[str, LaneResult]
    evidence_before: int
    evidence_after: int
    paths_before: int
    paths_after: int

    @property
    def degraded(self) -> bool:
        return any(row.status in {"failed", "partial"} for row in self.lanes.values())

    def to_dict(self) -> dict[str, Any]:
        from dataclasses import asdict
        lanes = {}
        for key, value in self.lanes.items():
            item = asdict(value)
            item.pop("payload", None)
            lanes[key] = item
        return {
            "lanes": lanes, "evidence_before": self.evidence_before,
            "evidence_after": self.evidence_after, "paths_before": self.paths_before,
            "paths_after": self.paths_after, "degraded": self.degraded,
        }


def _run_lane(name: str, function: Callable[[], Any]) -> LaneResult:
    started = time.perf_counter()
    try:
        payload = function()
        status, error, metadata = "ok", "", {}
        if isinstance(payload, Mapping):
            trace = payload.get("graph_context") if name == "graph" else payload
            trace = trace if isinstance(trace, Mapping) else payload
            reports = [row for row in trace.get("operators") or [] if isinstance(row, Mapping)]
            failures = [row for row in reports
                        if row.get("status") in _FAILED_LANE_STATUSES | {"partial"}]
            source_status = str(trace.get("status") or "ok")
            if source_status in _FAILED_LANE_STATUSES:
                status = "failed"
            elif source_status == "partial" or failures:
                status = "failed" if reports and all(
                    row.get("status") in _FAILED_LANE_STATUSES for row in reports) else "partial"
            if status != "ok":
                error = "; ".join(str(row.get("reason") or row.get("error") or row.get("status"))
                                  for row in failures)
                error = error or str(trace.get("reason") or trace.get("error") or source_status)
                metadata = {"source_status": source_status, "failed_scopes": failures}
        return LaneResult(name, status, payload=payload, error=error, metadata=metadata,
                          elapsed_ms=round((time.perf_counter() - started) * 1000, 2))
    except Exception as error:  # lane isolation is an explicit product behavior
        return LaneResult(name, "failed", error=f"{type(error).__name__}: {error}",
                          elapsed_ms=round((time.perf_counter() - started) * 1000, 2))


def _text_hits(payload: Any) -> tuple[list[Mapping[str, Any]], dict[str, Any]]:
    if isinstance(payload, Mapping):
        return list(payload.get("results") or payload.get("evidence") or []), dict(payload)
    return list(payload or []), {}


def merge_text_lane(state: ResearchState, payload: Any, *, entry: str = "initial_text") -> dict[str, int]:
    hits, report = _text_hits(payload)
    before = len(state.evidence)
    duplicates = 0
    for hit in hits:
        old = len(state.evidence)
        evidence_id = state.add_evidence(hit, "text", entry=entry)
        if evidence_id and len(state.evidence) == old:
            duplicates += 1
    trace = report.get("retrieval_trace") or {}
    for query in trace.get("query_lanes") or report.get("executed_queries") or []:
        value = str(query.get("query") if isinstance(query, Mapping) else query).strip()
        if value and value not in state.visited["text_queries"]:
            state.visited["text_queries"].append(value)
    return {"added": len(state.evidence) - before, "duplicates": duplicates,
            "unique": sum("text" in row.source_lanes and len(row.source_lanes) == 1
                          for row in state.evidence.values())}


def _graph_steps(provenance: Mapping[str, Any]) -> list[RelationStep]:
    output = []
    for raw in provenance.get("event_path") or []:
        predicate = str(raw.get("original_relation") or raw.get("predicate") or "unresolved")
        kind = str(raw.get("relation_kind") or classify_relation(predicate, raw.get("field_path") or ""))
        output.append(RelationStep(
            source=str(raw.get("from_record") or raw.get("original_source_record") or ""),
            predicate=predicate,
            target=str(raw.get("to_record") or ""),
            direction=str(raw.get("traversal_direction") or raw.get("direction") or "out"),
            relation_kind=kind,
            conditions=dict(raw.get("conditions") or {}),
            evidence_ids=[str(value) for value in raw.get("evidence_ids") or []],
            experiment_scope=str(provenance.get("experiment_ref") or ""),
            sample_scope=str(provenance.get("sample_ref") or ""),
        ))
    if not output and provenance.get("entity_id") and provenance.get("record_id"):
        # Entity membership can bridge papers for discovery, but remains an
        # unresolved conceptual candidate rather than a scientific or causal fact.
        output.append(RelationStep(
            source=str(provenance.get("entity_id")),
            predicate="conceptual_candidate_link",
            target=str(provenance.get("record_id")),
            relation_kind=RelationKind.UNRESOLVED.value,
            experiment_scope=str(provenance.get("experiment_ref") or ""),
            sample_scope=str(provenance.get("sample_ref") or ""),
        ))
    return output


def merge_graph_lane(state: ResearchState, payload: Any, *, operator: str = "graph_discovery") -> dict[str, int]:
    if not isinstance(payload, Mapping):
        payload = {"results": list(payload or [])}
    hits = list(payload.get("results") or [])
    trace = dict(payload.get("graph_context") or payload.get("trace") or {})
    evidence_before = len(state.evidence)
    paths_before = len(state.relation_paths)
    duplicates = 0
    for hit in hits:
        old = len(state.evidence)
        evidence_id = state.add_evidence(hit, "graph", entry=operator)
        if evidence_id and len(state.evidence) == old:
            duplicates += 1
        for provenance in hit.get("graph_provenance") or []:
            steps = _graph_steps(provenance)
            if not steps:
                continue
            for step in steps:
                # An endpoint citation does not substantiate every relation
                # traversed to reach it. Keep only explicitly attached sources.
                step.evidence_ids = [value for value in step.evidence_ids if value in state.evidence]
            state.add_relation_path(
                str(provenance.get("operator") or operator), steps,
                boundary={
                    "experiment_ref": provenance.get("experiment_ref"),
                    "sample_ref": provenance.get("sample_ref"),
                    "endpoint_evidence_ids": [evidence_id] if evidence_id else [],
                    "comparison_candidates": list(provenance.get("comparison_candidates") or []),
                },
                applicability_gaps=[
                    "逐条关系的原文支持尚未核验；终点原文不构成整条路径的证明。",
                    *(["配对对象的条件、测量定义与适用范围仍需逐项核对。"]
                      if provenance.get("comparison_candidates") else []),
                ],
                verified_to_source=False,
            )
            for step in steps:
                for node in (step.source, step.target):
                    if node and node not in state.visited["graph_nodes"]:
                        state.visited["graph_nodes"].append(node)
    for frontier in trace.get("unvisited_frontier") or []:
        item = {"lane": "graph", **dict(frontier)}
        if item not in state.ledger.unvisited_frontiers:
            state.ledger.unvisited_frontiers.append(item)
    return {
        "added": len(state.evidence) - evidence_before,
        "paths": len(state.relation_paths) - paths_before,
        "duplicates": duplicates,
        "unique": sum("graph" in row.source_lanes and len(row.source_lanes) == 1
                      for row in state.evidence.values()),
    }


def discover_parallel(
    state: ResearchState,
    text_discover: Callable[[], Any],
    graph_discover: Callable[[], Any],
    *,
    text_entry: str = "initial_text",
    graph_operator: str = "graph_discovery",
) -> DiscoveryReport:
    """Run the first text and graph lanes concurrently, then merge deterministically."""
    state.register_retrieval_call()
    evidence_before = len(state.evidence)
    paths_before = len(state.relation_paths)
    lanes: dict[str, LaneResult] = {}
    with ThreadPoolExecutor(max_workers=2, thread_name_prefix="dual-discovery") as executor:
        futures = {
            executor.submit(_run_lane, "text", text_discover): "text",
            executor.submit(_run_lane, "graph", graph_discover): "graph",
        }
        for future in as_completed(futures):
            result = future.result()
            lanes[result.lane] = result
    # Merge in stable lane order regardless of completion timing.
    text = lanes["text"]
    if text.status in {"ok", "partial"}:
        counts = merge_text_lane(state, text.payload, entry=text_entry)
        text.added_evidence, text.duplicate_evidence, text.unique_evidence = (
            counts["added"], counts["duplicates"], counts["unique"])
    if text.status != "ok":
        state.degradation["text"] = text.error
        state.gaps.append({"lane": "text", "reason": "lane_" + text.status,
                           "detail": text.error, "open": True})
    graph = lanes["graph"]
    if graph.status in {"ok", "partial"}:
        counts = merge_graph_lane(state, graph.payload, operator=graph_operator)
        graph.added_evidence, graph.added_paths = counts["added"], counts["paths"]
        graph.duplicate_evidence, graph.unique_evidence = counts["duplicates"], counts["unique"]
    if graph.status != "ok":
        state.degradation["graph"] = graph.error
        state.gaps.append({"lane": "graph", "reason": "lane_" + graph.status,
                           "detail": graph.error, "open": True,
                           "failed_scopes": graph.metadata.get("failed_scopes", [])})
    state.run.phase = "discovery_merged"
    return DiscoveryReport(
        lanes=lanes,
        evidence_before=evidence_before,
        evidence_after=len(state.evidence),
        paths_before=paths_before,
        paths_after=len(state.relation_paths),
    )


def lane_contributions(state: ResearchState) -> dict[str, Any]:
    text_only = [key for key, row in state.evidence.items() if row.source_lanes == ["text"]]
    graph_only = [key for key, row in state.evidence.items() if row.source_lanes == ["graph"]]
    shared = [key for key, row in state.evidence.items() if set(row.source_lanes) == {"text", "graph"}]
    return {
        "text_only": text_only, "graph_only": graph_only, "shared": shared,
        "unique_source_count": len(state.evidence),
        "lane_mentions": len(text_only) + len(graph_only) + 2 * len(shared),
        "deduplication_policy": "same document/chunk/source hash counts once",
    }
