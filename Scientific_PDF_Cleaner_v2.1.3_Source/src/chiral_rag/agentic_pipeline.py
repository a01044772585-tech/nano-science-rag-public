from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

from .adaptive_multihop import MultiHopConfig, analyze_single_hop, extract_question_entities
from .request_reuse import query_key, note_duplicate_query
from .evidence_handoff import EvidenceHandoff


ALLOWED_AGENT_CONDITIONS = {
    "multiple_independent_facts", "cross_material_or_paper", "comparison_summary_derivation",
    "property_synthesis_design",
}


def _merge_hop_evidence(
    accumulated: list[dict], seen: set[str], items: Sequence[Mapping[str, Any]],
    maximum: int, *, hop: int,
) -> tuple[list[dict], list[str]]:
    """Merge a focused hop while reserving space for newly found evidence.

    Reranker scores from different queries are not directly comparable.  The
    previous append-only implementation filled the evidence cap on hop one, so
    later gap-filling retrievals could add exactly zero chunks.  We retain the
    strongest prefix of the current evidence and reserve up to one third of the
    final window for the new hop.
    """
    fresh: list[dict] = []
    for rank, raw in enumerate(items, 1):
        item = dict(raw)
        chunk_id = str(item.get("chunk_id") or "")
        if not chunk_id or chunk_id in seen:
            continue
        seen.add(chunk_id)
        item["retrieval_hop"] = hop
        item["hop_rank"] = rank
        fresh.append(item)
    if not fresh or maximum <= 0:
        return [], []
    room = max(0, maximum - len(accumulated))
    accepted = fresh[:room]
    accumulated.extend(accepted)
    remaining = fresh[room:]
    if not remaining:
        return accepted, []
    replace_count = min(len(remaining), max(1, maximum // 3), len(accumulated))
    if replace_count <= 0:
        return accepted, []
    dropped = [str(item.get("chunk_id") or "") for item in accumulated[-replace_count:]]
    replacements = remaining[:replace_count]
    accumulated[-replace_count:] = replacements
    accepted.extend(replacements)
    return accepted, dropped


def _audit_supports_continuation(audit: Mapping[str, Any]) -> bool:
    return bool(
        audit.get("grounding_valid")
        and audit.get("continue_retrieval")
        and audit.get("next_queries")
        and (audit.get("missing_information") or audit.get("conflicts"))
    )


def run_agentic_rag(
    question: str, plan: Mapping[str, Any], initial_report: Mapping[str, Any],
    initial_audit: Mapping[str, Any], retrieve_fn: Callable[[str, int], Mapping[str, Any]],
    audit_fn: Callable[[str, Mapping[str, Any], Sequence[Mapping[str, Any]]], Mapping[str, Any]],
    generate_fn: Callable[[str, Sequence[Mapping[str, Any]]], Mapping[str, Any]],
    config: MultiHopConfig,
    organize_fn=None,
) -> dict[str, Any]:
    accumulated = [dict(item, retrieval_hop=1, hop_rank=index) for index, item in enumerate(initial_report.get("results") or [], 1)]
    seen = {str(item.get("chunk_id")) for item in accumulated}
    pseudo_answer = {
        "answerability": "supported" if initial_audit.get("evidence_sufficient") else "insufficient",
        "grounding_valid": initial_audit.get("grounding_valid"),
        "citation_ids": [
            str(eid) for item in initial_audit.get("covered_subquestions") or []
            if isinstance(item, Mapping) for eid in item.get("evidence_ids") or []
        ],
        "structured_response": {"missing_information": initial_audit.get("missing_information") or []},
    }
    deterministic = analyze_single_hop(question, initial_report, pseudo_answer, config)
    planner_allowed = bool(
        plan.get("requires_agent")
        and set(plan.get("condition_codes") or []) & ALLOWED_AGENT_CONDITIONS
    )
    auditor_allowed = _audit_supports_continuation(initial_audit)
    agent_started = bool(
        not initial_audit.get("evidence_sufficient")
        and (planner_allowed or auditor_allowed or deterministic.get("escalate"))
        and initial_audit.get("continue_retrieval")
    )
    hops: list[dict[str, Any]] = [{
        "hop": 1, "query": question,
        "new_chunk_ids": [item.get("chunk_id") for item in accumulated],
        "retrieval_latency_ms": initial_report.get("latency_ms"),
        "retrieval_trace": dict(initial_report.get("retrieval_trace") or {}),
        "auditor": dict(initial_audit),
    }]
    current_audit = dict(initial_audit)
    candidate_pool = list(initial_report.get('candidate_seeds') or initial_report.get('results') or [])
    if agent_started:
        from .design_routing import discovery_queries
        discovery = discovery_queries(plan) if plan.get('task_type') == 'synthesis_design' and not (plan.get('source_scope') or {}).get('strict') else []
        queued: list[str] = []
        queued.extend(discovery)
        queued.extend(current_audit.get("next_queries") or [])
        queued.extend(item.get("question", "") for item in plan.get("subquestions") or [])
        queued.extend(plan.get("initial_queries") or [])
        attempted_queries = {query_key(question), *(
            query_key(value) for value in initial_report.get("executed_queries") or [] if str(value).strip()
        )}
        hop_number = 2
        while queued and hop_number <= config.max_hops:
            query = str(queued.pop(0)).strip()
            if not query:
                continue
            if query_key(query) in attempted_queries:
                note_duplicate_query()
                continue
            attempted_queries.add(query_key(query))
            report = retrieve_fn(query, config.per_hop_top_k)
            previous_signature = EvidenceHandoff.fingerprint(accumulated)
            if organize_fn:
                previous_ids = {x.get('chunk_id') for x in accumulated}
                pool_ids = {x.get('chunk_id') for x in candidate_pool}
                candidate_pool.extend(x for x in (report.get('candidate_seeds') or report.get('results') or []) if x.get('chunk_id') not in pool_ids)
                organized = organize_fn(candidate_pool)
                accumulated = [dict(x) for x in organized['results']]
                current_ids = {x.get('chunk_id') for x in accumulated}
                new_items = [x for x in accumulated if x.get('chunk_id') not in previous_ids]
                dropped_ids = list(previous_ids - current_ids)
                raw_trace = dict(report.get('retrieval_trace') or {})
                organized_trace = dict(organized.get('retrieval_trace') or {})
                if organized_trace.get('protocol_context_expansion') is not None:
                    raw_trace['protocol_context_expansion'] = organized_trace['protocol_context_expansion']
                report = {**report, 'retrieval_trace': raw_trace}
            else:
                new_items, dropped_ids = _merge_hop_evidence(
                    accumulated, seen, report.get("results") or [],
                    config.max_final_evidence, hop=hop_number,
                )
            audit_needed = previous_signature != EvidenceHandoff.fingerprint(accumulated)
            if audit_needed:
                current_audit = dict(audit_fn(question, plan, accumulated))
            hops.append({
                "hop": hop_number, "query": query,
                "new_chunk_ids": [item.get("chunk_id") for item in new_items],
                "dropped_chunk_ids": dropped_ids,
                "retrieval_latency_ms": report.get("latency_ms"),
                "retrieval_trace": dict(report.get("retrieval_trace") or {}),
                "auditor": current_audit,
                "audit_reused": not audit_needed,
                "stop_reason": "no_new_evidence" if not audit_needed else None,
            })
            if not audit_needed:
                # A duplicate packet does not justify another audit or generic
                # facets, but a different explicit gap query can still help.
                queued = [str(value).strip() for value in discovery + list(current_audit.get("next_queries") or [])
                          if str(value).strip() and query_key(value) not in attempted_queries]
                if queued:
                    hops[-1]["stop_reason"] = None
                    hop_number += 1
                    continue
                break
            if not current_audit.get("continue_retrieval"):
                break
            if current_audit.get("evidence_sufficient") and current_audit.get("grounding_valid"):
                break
            # The audit after each hop may discover a new gap.  Enqueue those
            # queries immediately instead of freezing the queue before hop two.
            next_actions = []
            for value in current_audit.get("next_queries") or []:
                next_query = str(value).strip()
                if next_query and query_key(next_query) not in attempted_queries and query_key(next_query) not in {query_key(v) for v in next_actions}:
                    next_actions.append(next_query)
            remaining_discovery = [value for value in discovery if query_key(value) not in attempted_queries]
            queued = remaining_discovery + next_actions + [value for value in queued if value not in next_actions and value not in remaining_discovery]
            hop_number += 1
    generated = dict(generate_fn(question, accumulated))
    id_map = {str(item.get("chunk_id")): f"E{index}" for index, item in enumerate(accumulated, 1)}
    for hop in hops:
        hop["evidence"] = [{
            "evidence_id": id_map.get(str(item.get("chunk_id"))),
            "chunk_id": item.get("chunk_id"), "doi": item.get("doi"),
            "context_id": item.get("context_id"), "document_role": item.get("document_role"),
            "section_path": item.get("section_path"), "rerank_score": item.get("rerank_score"),
        } for item in accumulated if item.get("chunk_id") in set(hop["new_chunk_ids"])]
        hop["retained_chunk_ids"] = [
            item.get("chunk_id") for item in accumulated
            if item.get("chunk_id") in set(hop["new_chunk_ids"])
        ]
    return {
        "route": "agentic_multi_hop" if len(hops) > 1 else "single_hop",
        "agent_started": agent_started, "hop_count": len(hops), "planner": dict(plan),
        "routing_analysis": deterministic, "hops": hops, "evidence": accumulated,
        "answer": generated, "shared_chunk_store": True,
        "candidate_seeds": candidate_pool,
        "agent_policy": "llm_proposes_actions_deterministic_policy_validates",
    }
