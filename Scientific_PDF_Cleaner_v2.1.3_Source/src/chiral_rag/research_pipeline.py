"""Bounded dual-drive research-design pipeline.

The pipeline is dependency-injected so retrieval, graph access, and model calls
can be regression-tested without network or GPU dependencies.  A standard run
uses four generative stages: planning, drafts, one critique/revision, and final
writing.  Retrieval is programmatically forbidden once final writing begins.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Callable, Mapping

from .research_discovery import (
    build_text_subquestions, discover_parallel, lane_contributions,
)
from .research_state import PriorArtStatus, ResearchState, ResearchStateStore


@dataclass
class ResearchPipelineServices:
    planner: Callable[[str], Mapping[str, Any]]
    text_discover: Callable[[Mapping[str, Any], list[dict[str, str]]], Any]
    graph_discover: Callable[[Mapping[str, Any]], Any]
    draft_hypotheses: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    critique: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    final_writer: Callable[[Mapping[str, Any]], Mapping[str, Any]]
    investigate: Callable[[ResearchState, list[str]], Mapping[str, Any]] | None = None
    final_assessment: Callable[[ResearchState, Mapping[str, Any]], Mapping[str, Any]] | None = None
    generation_scheduler: Any | None = None
    generation_batchers: Mapping[str, Callable[[list[Any]], list[Any]]] | None = None
    spectra_discover: Callable[[ResearchState], list[dict[str, Any]]] | None = None
    variant: str = "dual_drive"  # text_rag | graph_ideas_rag | dual_drive


def _record_generation_call(state: ResearchState, result: Mapping[str, Any]) -> None:
    # A shared evaluation plan may be a real cache hit. Preserve zero actual
    # provider calls; callers without explicit accounting remain one call.
    calls = max(0, int(result["api_calls"])) if "api_calls" in result else 1
    if state.run.generation_calls + calls > state.run.budget.generation_calls:
        raise RuntimeError("research_generation_call_budget_exceeded")
    state.run.generation_calls += calls


def _generation_call(services: ResearchPipelineServices, stage: str,
                     function: Callable[[Any], Mapping[str, Any]], payload: Any) -> Mapping[str, Any]:
    if services.generation_scheduler is None:
        return function(payload)
    batcher = (services.generation_batchers or {}).get(stage)
    return services.generation_scheduler.call(
        stage, function, payload, batch_key=f"research:{stage}", batch_function=batcher,
    )


def allocate_research_context(state: ResearchState, *, max_characters: int = 120000,
                              include_graph_only: bool = True,
                              include_ids: set[str] | None = None) -> dict[str, Any]:
    """Allocate context by source utility while keeping every source addressable."""
    rows = [row for row in state.evidence.values()
            if (include_graph_only or "text" in row.source_lanes or "spectra" in row.source_lanes)
            and (include_ids is None or row.evidence_ref_id in include_ids)]
    rows.sort(key=lambda row: (
        "spectra" not in row.source_lanes,
        not bool({"amounts_concentrations", "addition_order", "time_temperature_conditions"}
                 .intersection(row.protocol_fields)),
        -len(row.protocol_fields),
        -len(row.source_lanes),
        row.evidence_ref_id,
    ))
    evidence = []
    used = 0
    omitted = []
    for row in rows:
        base = {
            "evidence_ref_id": row.evidence_ref_id,
            "doi": row.doi,
            "context_id": row.context_id,
            "document_id": row.document_id,
            "chunk_id": row.chunk_id,
            "source_lanes": row.source_lanes,
            "experiment_scope": row.experiment_scope,
            "sample_scope": row.sample_scope,
            "branch_segments": row.branch_segments,
            "protocol_fields": row.protocol_fields,
            "quality_flags": row.quality_flags,
        }
        remaining = max_characters - used
        if remaining <= 0:
            omitted.append({"evidence_ref_id": row.evidence_ref_id, "reason": "context_budget"})
            continue
        if len(row.text) <= remaining:
            base["text"] = row.text
            base["context_truncated"] = False
            used += len(row.text)
        elif row.protocol_fields and remaining >= 240:
            # Source storage remains intact; only the model handoff is fieldized.
            # The omission is explicit and the stable ref still opens the source.
            base["text"] = row.text[:remaining]
            base["context_truncated"] = True
            used += len(base["text"])
            omitted.append({"evidence_ref_id": row.evidence_ref_id,
                            "reason": "fieldized_excerpt_due_to_context_budget"})
        else:
            omitted.append({"evidence_ref_id": row.evidence_ref_id, "reason": "context_budget"})
            continue
        evidence.append(base)
    paths = []
    for path in state.relation_paths.values():
        paths.append({
            "path_id": path.path_id, "operator": path.operator,
            "steps": [asdict(step) for step in path.steps],
            "boundary": path.boundary, "applicability_gaps": path.applicability_gaps,
            "verified_to_source": path.verified_to_source,
        })
    return {
        "evidence": evidence,
        "relation_paths": paths,
        "allowed_evidence_ids": [row["evidence_ref_id"] for row in evidence],
        "allowed_relation_path_ids": [row["path_id"] for row in paths],
        "context_budget": {"max_characters": max_characters, "used_characters": used,
                           "omitted_or_fieldized": omitted},
        "gaps": state.gaps,
        "degradation": state.degradation,
        "unvisited_frontiers": state.ledger.unvisited_frontiers,
        "spectrum_policy": "spectra 为图中估读。相关读数作为假设依据时必须在 premise_ids 引用其 ER 编号，注明页码、单位与约值。不要按颜色推断样品或用偏移高度比较强度，不把估读当配方参数或独立重复实验。",
        "scope_notice": "预算内已访问范围，不表示已经查全。",
    }


def _apply_drafts(state: ResearchState, result: Mapping[str, Any]) -> list[str]:
    key_to_id = {}
    for raw in result.get("hypotheses") or []:
        hypothesis_id = state.add_hypothesis(
            str(raw.get("target") or ""), str(raw.get("intervention") or ""),
            str(raw.get("expected_mechanism") or ""), str(raw.get("expected_outcome") or ""),
            premise_ids=list(raw.get("premise_ids") or []),
            relation_path_ids=list(raw.get("relation_path_ids") or []),
            new_inference=str(raw.get("new_inference") or ""),
            competing_explanations=list(raw.get("competing_explanations") or []),
            discriminating_predictions=list(raw.get("discriminating_predictions") or []),
            falsification_conditions=list(raw.get("falsification_conditions") or []),
            execution_gaps=list(raw.get("execution_gaps") or []),
            mechanism_key=str(raw.get("mechanism_key") or ""),
            selection_reason=str(raw.get("selection_reason") or ""),
        )
        key_to_id[str(raw.get("candidate_key") or hypothesis_id)] = hypothesis_id
    selected = []
    for key in result.get("selected_candidate_keys") or []:
        hypothesis_id = key_to_id.get(str(key))
        if hypothesis_id and hypothesis_id not in selected:
            selected.append(hypothesis_id)
    if not selected:
        selected = list(key_to_id.values())[:state.run.budget.deep_candidates]
    selected = selected[:state.run.budget.deep_candidates]
    for hypothesis_id, hypothesis in state.hypotheses.items():
        hypothesis.status = "deep_candidate" if hypothesis_id in selected else "draft_only"
    for raw in result.get("eliminated") or []:
        state.ledger.eliminated.append(dict(raw))
    return selected


def _critique_context(state: ResearchState, selected: list[str], *, include_graph_only: bool = True,
                      changed_evidence_ids: set[str] | None = None) -> dict[str, Any]:
    premise_ids = {
        evidence_id for hypothesis_id in selected if hypothesis_id in state.hypotheses
        for evidence_id in state.hypotheses[hypothesis_id].premise_ids
    }
    path_ids = {
        path_id for hypothesis_id in selected if hypothesis_id in state.hypotheses
        for path_id in state.hypotheses[hypothesis_id].relation_path_ids
    }
    path_evidence = {
        evidence_id for path_id in path_ids if path_id in state.relation_paths
        for step in state.relation_paths[path_id].steps for evidence_id in step.evidence_ids
    }
    changed = set(changed_evidence_ids or set())
    verification_ids = premise_ids | path_evidence | changed
    return {
        "hypotheses": [asdict(state.hypotheses[value]) for value in selected if value in state.hypotheses],
        "allowed_hypothesis_ids": [value for value in selected if value in state.hypotheses],
        "evidence_summary": allocate_research_context(
            state, max_characters=80000, include_graph_only=include_graph_only,
            include_ids=verification_ids or None,
        ),
        "verification_delta": {
            "changed_evidence_ids": sorted(changed),
            "reused_premise_evidence_ids": sorted(premise_ids | path_evidence),
            "policy": "re-check changed evidence and selected premises only; unchanged background is reused",
        },
        "instruction": "one concentrated critique; verify only the supplied changed evidence and selected premises; mark new gaps without triggering retrieval",
    }


def _apply_critique(state: ResearchState, selected: list[str], result: Mapping[str, Any]) -> list[str]:
    revised_ids = []
    by_id = {str(row.get("hypothesis_id") or ""): row for row in result.get("revisions") or []
             if isinstance(row, Mapping)}
    for hypothesis_id in selected:
        hypothesis = state.hypotheses[hypothesis_id]
        raw = by_id.get(hypothesis_id)
        if not raw:
            revised_ids.append(hypothesis_id)
            continue
        changes = {
            "target": str(raw.get("target") or hypothesis.target),
            "intervention": str(raw.get("intervention") or hypothesis.intervention),
            "expected_mechanism": str(raw.get("expected_mechanism") or hypothesis.expected_mechanism),
            "expected_outcome": str(raw.get("expected_outcome") or hypothesis.expected_outcome),
            "competing_explanations": list(raw.get("competing_explanations") or hypothesis.competing_explanations),
            "discriminating_predictions": list(raw.get("discriminating_predictions") or hypothesis.discriminating_predictions),
            "falsification_conditions": list(raw.get("falsification_conditions") or hypothesis.falsification_conditions),
            "execution_gaps": list(dict.fromkeys([
                *hypothesis.execution_gaps,
                *(str(v) for v in raw.get("unresolved_gaps") or []),
                *(str(v) for v in raw.get("confounders") or []),
            ])),
        }
        # Novelty belongs to the checked scientific proposition, not to the
        # model's change label. Any edited core field conservatively requires
        # rechecking; whitespace-only edits preserve the existing check.
        core_fields = ("target", "intervention", "expected_mechanism", "expected_outcome")
        core_changed = any(
            " ".join(str(changes[key]).split())
            != " ".join(str(getattr(hypothesis, key)).split())
            for key in core_fields
        )
        if core_changed or bool(raw.get("substantive_change")):
            revised_id = state.revise_hypothesis(hypothesis_id, **changes)
            state.hypotheses[hypothesis_id].status = "superseded"
            state.hypotheses[revised_id].status = "revised_candidate"
            revised_ids.append(revised_id)
        else:
            for key, value in changes.items():
                setattr(hypothesis, key, value)
            hypothesis.status = "revised_candidate"
            revised_ids.append(hypothesis_id)
    return revised_ids


def _final_context(state: ResearchState, selected: list[str], *, include_graph_only: bool = True) -> dict[str, Any]:
    selected_hypotheses = [state.hypotheses[value] for value in selected if value in state.hypotheses]
    selected_path_ids = {
        path_id for hypothesis in selected_hypotheses for path_id in hypothesis.relation_path_ids
        if path_id in state.relation_paths
    }
    selected_evidence_ids = {
        evidence_id for hypothesis in selected_hypotheses for evidence_id in hypothesis.premise_ids
        if evidence_id in state.evidence
    }
    for path_id in selected_path_ids:
        path = state.relation_paths[path_id]
        selected_evidence_ids.update(
            evidence_id for step in path.steps for evidence_id in step.evidence_ids
            if evidence_id in state.evidence
        )
        selected_evidence_ids.update(
            evidence_id for evidence_id in path.boundary.get("endpoint_evidence_ids") or []
            if evidence_id in state.evidence
        )
    source = allocate_research_context(
        state, include_graph_only=include_graph_only, include_ids=selected_evidence_ids,
    )
    source["relation_paths"] = [
        row for row in source["relation_paths"] if row["path_id"] in selected_path_ids
    ]
    source["allowed_relation_path_ids"] = [row["path_id"] for row in source["relation_paths"]]
    return {
        "goal": state.run.goal,
        "constraints": state.run.constraints,
        "hypotheses": [asdict(value) for value in selected_hypotheses],
        "allowed_hypothesis_ids": selected,
        **source,
        "prior_art_policy": "local-only unless an explicit external check is recorded; substantive revisions are pending recheck",
    }


def run_research_pipeline(
    question: str,
    services: ResearchPipelineServices,
    *,
    versions: Mapping[str, str] | None = None,
    user_scope: Mapping[str, Any] | None = None,
    store: ResearchStateStore | None = None,
) -> dict[str, Any]:
    plan = dict(_generation_call(services, "plan", services.planner, question))
    if services.variant not in {"text_rag", "graph_ideas_rag", "dual_drive"}:
        raise ValueError("unknown research evaluation variant")
    state = ResearchState.create(
        str(plan.get("goal") or question),
        constraints={"hard": list(plan.get("hard_constraints") or []),
                     "unknown": list(plan.get("unknown_constraints") or [])},
        user_scope=user_scope, versions=versions,
    )
    _record_generation_call(state, plan)
    state.run.phase = "planned"
    if store: store.save(state)

    subquestions = build_text_subquestions(question, plan)
    discovery = discover_parallel(
        state,
        lambda: services.text_discover(plan, subquestions),
        lambda: services.graph_discover(plan),
        text_entry="initial_research_text",
        graph_operator="four_operator_graph_discovery",
    )
    if services.spectra_discover:
        for hit in services.spectra_discover(state):
            state.add_evidence(hit, "spectra", entry="digitized_curve")
    if store: store.save(state)

    include_graph_only = services.variant == "dual_drive"
    draft_context = allocate_research_context(state, include_graph_only=include_graph_only)
    draft_context.update({"goal": state.run.goal, "constraints": state.run.constraints,
                          "text_subquestions": subquestions})
    drafts = dict(_generation_call(
        services, "draft", services.draft_hypotheses, draft_context,
    ))
    _record_generation_call(state, drafts)
    selected = _apply_drafts(state, drafts)
    evidence_before_investigation = set(state.evidence)
    state.run.phase = "hypotheses_drafted"
    if store: store.save(state)

    investigation = {}
    if services.investigate is not None:
        investigation = dict(services.investigate(state, selected))
        selected = [value for value in investigation.get("selected_hypothesis_ids") or selected
                    if value in state.hypotheses][:state.run.budget.deep_candidates]
    state.run.phase = "investigation_complete"
    if store: store.save(state)

    changed_evidence_ids = set(state.evidence) - evidence_before_investigation
    state.ledger.transitions.append({
        "type":"incremental_verification", "changed_evidence_ids":sorted(changed_evidence_ids),
        "reused_evidence_count":len(evidence_before_investigation),
    })
    critique = dict(_generation_call(
        services, "critique", services.critique,
        _critique_context(
            state, selected, include_graph_only=include_graph_only,
            changed_evidence_ids=changed_evidence_ids,
        ),
    ))
    _record_generation_call(state, critique)
    revised = _apply_critique(state, selected, critique)
    state.run.phase = "critique_complete"
    if store: store.save(state)

    state.mark_final_answer_started()
    final = dict(_generation_call(
        services, "final", services.final_writer,
        _final_context(state, revised, include_graph_only=include_graph_only),
    ))
    _record_generation_call(state, final)
    state.run.phase = "complete"
    assessment = dict(services.final_assessment(state, final)) if services.final_assessment else {
        "status": "not_configured", "controls_release": False,
    }
    if store: store.save(state)
    return {
        "schema_version": "research-pipeline-v1",
        "mode": "research_design",
        "variant": services.variant,
        "request_id": state.run.request_id,
        "plan": plan,
        "text_subquestions": subquestions,
        "discovery": discovery.to_dict(),
        "lane_contributions": lane_contributions(state),
        "drafts": drafts,
        "investigation": investigation,
        "critique": critique,
        "answer": final,
        "assessment": assessment,
        "released": True,
        "generation_calls": state.run.generation_calls,
        "retrieval_calls_after_final": state.run.retrieval_calls_after_final,
        "generation_scheduler": (
            services.generation_scheduler.metrics() if services.generation_scheduler is not None else None
        ),
        "research_state": state.to_dict(),
    }
