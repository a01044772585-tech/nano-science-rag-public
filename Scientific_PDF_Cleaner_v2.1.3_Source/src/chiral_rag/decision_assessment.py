"""Alibaba Cloud Model Studio decision layer for generated RAG answers.

The Bailian decision model implements the TypeSafe System One contract.  It
makes bounded, typed decisions without writing an explanation and never
controls whether the answer is shown.  Human-readable basis statements are
derived deterministically from the evidence packet and returned probabilities.
"""
from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Mapping, Sequence
from typing import Any


API_KEY_ENV = "DASHSCOPE_API_KEY"
WORKSPACE_ID_ENV = "BAILIAN_WORKSPACE_ID"
BASE_URL_ENV = "BAILIAN_DECISION_BASE_URL"
MODEL_ENV = "BAILIAN_DECISION_MODEL"
DEFAULT_BASE_URL = ""
DEFAULT_MODEL = "decision-model-preview"
PROVIDER = "阿里云百炼"
MAX_STATE_CHARACTERS = 60_000
MAX_EVIDENCE_ITEMS = 16
MAX_EVIDENCE_CHARACTERS = 2_800


class DecisionAssessmentError(RuntimeError):
    pass


def decision_endpoint(base_url: str = "", workspace_id: str = "") -> str:
    """Resolve the Beijing System One endpoint without exposing credentials."""
    root = (base_url or "").strip().rstrip("/")
    if not root:
        workspace = (workspace_id or "").strip()
        if not workspace:
            return ""
        root = f"https://{workspace}.cn-beijing.maas.aliyuncs.com/compatible-mode"
    if root.endswith("/v1/systemone"):
        return root
    return root + "/v1/systemone"


def _field(value: Mapping[str, Any] | Any, key: str, default: Any = None) -> Any:
    return value.get(key, default) if isinstance(value, Mapping) else getattr(value, key, default)


def _citation_numbers(generated: Mapping[str, Any], evidence_count: int) -> tuple[list[int], list[str]]:
    raw: list[Any] = list(generated.get("citation_ids") or [])
    for claim in (generated.get("structured_response") or {}).get("claims") or []:
        if isinstance(claim, Mapping):
            raw.extend(claim.get("evidence_ids") or [])
    valid: list[int] = []
    invalid: list[str] = []
    for value in raw:
        label = str(value).strip().upper()
        if label.startswith("E") and label[1:].isdigit():
            index = int(label[1:])
            if 1 <= index <= evidence_count:
                if index not in valid:
                    valid.append(index)
                continue
        if label and label not in invalid:
            invalid.append(label)
    return valid, invalid


def _compact_state(
    question: str,
    generated: Mapping[str, Any],
    evidence: Sequence[Mapping[str, Any]],
    evidence_audit: Mapping[str, Any] | None,
    route_boundaries: Mapping[str, Any] | None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    valid_citations, invalid_citations = _citation_numbers(generated, len(evidence))
    ranked_indexes = valid_citations + [
        index for index in range(1, len(evidence) + 1) if index not in valid_citations
    ]
    selected = ranked_indexes[:MAX_EVIDENCE_ITEMS]
    compact_evidence = []
    for index in selected:
        row = evidence[index - 1]
        text = str(_field(row, "text_clean", _field(row, "text", "")))
        compact_evidence.append({
            "evidence_id": f"E{index}",
            "doi": _field(row, "doi"),
            "source_role": _field(row, "document_role"),
            "section": list(_field(row, "section_path", []) or []),
            "page_start": _field(row, "page_start"),
            "page_end": _field(row, "page_end"),
            "passage": text[:MAX_EVIDENCE_CHARACTERS],
        })
    structured = generated.get("structured_response") or {}
    state = {
        "task": "Assess how well this already-generated scientific RAG answer is supported by the supplied evidence. Do not require external knowledge.",
        "user_question": question,
        "answer": str(generated.get("text") or ""),
        "claims": list(structured.get("claims") or []),
        "reported_missing_information": list(structured.get("missing_information") or []),
        "warnings": list(generated.get("warnings") or []),
        "valid_citation_ids": [f"E{index}" for index in valid_citations],
        "invalid_citation_ids": invalid_citations,
        "evidence_audit": {
            "evidence_sufficient": (evidence_audit or {}).get("evidence_sufficient"),
            "missing_information": list((evidence_audit or {}).get("missing_information") or []),
            "conflicts": list((evidence_audit or {}).get("conflicts") or []),
        },
        "route_boundaries": dict(route_boundaries or {}),
        "evidence": compact_evidence,
    }
    encoded = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    if len(encoded) > MAX_STATE_CHARACTERS:
        overflow = len(encoded) - MAX_STATE_CHARACTERS
        answer = state["answer"]
        state["answer"] = answer[:max(2_000, len(answer) - overflow - 100)]
    facts = {
        "evidence_count": len(evidence),
        "document_count": len({
            str(_field(item, "context_id", "") or _field(item, "doi", "") or _field(item, "document_id", ""))
            for item in evidence
        }),
        "valid_citation_count": len(valid_citations),
        "invalid_citations": invalid_citations,
        "missing_information": list(structured.get("missing_information") or [])
            or list((evidence_audit or {}).get("missing_information") or []),
        "reported_conflicts": list((evidence_audit or {}).get("conflicts") or []),
        "route_boundaries_passed": (route_boundaries or {}).get("passed"),
    }
    return state, facts


def _questions() -> dict[str, Any]:
    return {
        "overall_grip": {
            "type": "choice",
            "instructions": (
                "Choose the overall degree of confidence a reader should place in this answer, "
                "using only the supplied evidence, citation validity, missing information, and conflicts."
            ),
            "criteria": {
                "high": "The central answer and important conditions are directly supported, with no material conflict or key gap.",
                "medium": "The main direction is supported, but some conditions, details, or extrapolations remain uncertain.",
                "low": "Important conclusions depend on weak, indirect, incomplete, or conflicting evidence.",
                "indeterminate": "The supplied state is insufficient to make a meaningful assessment.",
            },
        },
        "evidence_support": {
            "type": "score",
            "instructions": "Rate how directly the supplied evidence supports the important claims in the answer.",
            "criteria": [
                "Important claims are not supported by the supplied evidence",
                "Only a minority of important claims are directly supported",
                "Most important claims are supported, with meaningful gaps",
                "The important claims and conditions are directly supported",
            ],
        },
        "material_conflict": {
            "type": "noul",
            "instructions": "Is there a material contradiction between the answer and the supplied evidence, or among evidence used for the same claim?",
            "criteria": {
                "true": "A contradiction could change the answer or a key experimental condition.",
                "false": "No material contradiction is visible in the supplied state.",
            },
        },
        "key_evidence_gap": {
            "type": "noul",
            "instructions": "Is a key piece of evidence missing for the answer's central conclusion or proposed protocol?",
            "criteria": {
                "true": "A central conclusion or protocol condition lacks direct evidence.",
                "false": "The central conclusion and necessary conditions have direct evidence.",
            },
        },
        "analogy_dependency": {
            "type": "noul",
            "instructions": "Does the answer materially depend on analogy or transfer from a different material, sample, or experimental setting?",
            "criteria": {
                "true": "A central recommendation is transferred from a non-identical setting.",
                "false": "The central answer is based on direct evidence for the target setting.",
            },
        },
    }


def _fallback(facts: Mapping[str, Any], status: str, message: str) -> dict[str, Any]:
    basis = _basis(facts, {})
    basis.append(message)
    return {
        "provider": PROVIDER,
        "model": None,
        "status": status,
        "overall_grip": "未完成",
        "overall_choice": None,
        "decision_probability": None,
        "decision_confidence": None,
        "probabilities": {},
        "evidence_support_score": None,
        "material_conflict_probability": None,
        "key_evidence_gap_probability": None,
        "analogy_dependency_probability": None,
        "basis": basis,
        "usage": {},
        "latency_ms": 0.0,
        "api_calls": 0,
        "decision_model_called": False,
        "controls_release": False,
    }


def _basis(facts: Mapping[str, Any], answers: Mapping[str, Any]) -> list[str]:
    basis = [
        f"最终证据包含 {facts.get('evidence_count', 0)} 个文本块，来自 {facts.get('document_count', 0)} 个文献上下文。"
    ]
    valid = int(facts.get("valid_citation_count") or 0)
    invalid = list(facts.get("invalid_citations") or [])
    if valid:
        basis.append(f"答案绑定了 {valid} 个有效证据编号。")
    if invalid:
        basis.append("存在无效证据编号：" + "、".join(invalid) + "。")
    missing = list(facts.get("missing_information") or [])
    if missing:
        basis.append(f"答案或证据审计仍记录 {len(missing)} 项关键信息缺口。")
    conflicts = list(facts.get("reported_conflicts") or [])
    if conflicts:
        basis.append(f"生成前的证据审计记录了 {len(conflicts)} 项冲突。")
    if facts.get("route_boundaries_passed") is False:
        basis.append("不同文献或路线的条件边界检查未完全通过。")
    conflict_probability = (answers.get("material_conflict") or {}).get("noul")
    gap_probability = (answers.get("key_evidence_gap") or {}).get("noul")
    analogy_probability = (answers.get("analogy_dependency") or {}).get("noul")
    if isinstance(conflict_probability, (int, float)) and conflict_probability >= 0.5:
        basis.append(f"百炼决策模型判断存在实质冲突的概率为 {conflict_probability:.1%}。")
    if isinstance(gap_probability, (int, float)) and gap_probability >= 0.5:
        basis.append(f"百炼决策模型判断存在关键证据缺口的概率为 {gap_probability:.1%}。")
    if isinstance(analogy_probability, (int, float)) and analogy_probability >= 0.5:
        basis.append(f"百炼决策模型判断答案依赖跨体系类比的概率为 {analogy_probability:.1%}。")
    if len(basis) == 1:
        basis.append("未发现程序可直接列出的证据编号、缺口或冲突异常。")
    return basis


def assess_answer_with_decision_model(
    question: str,
    generated: Mapping[str, Any],
    evidence: Sequence[Mapping[str, Any]],
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    workspace_id: str = "",
    model: str = DEFAULT_MODEL,
    evidence_audit: Mapping[str, Any] | None = None,
    route_boundaries: Mapping[str, Any] | None = None,
    timeout: int = 90,
    opener=urllib.request.urlopen,
) -> dict[str, Any]:
    state, facts = _compact_state(question, generated, evidence, evidence_audit, route_boundaries)
    endpoint = decision_endpoint(base_url, workspace_id)
    if not api_key or not endpoint:
        missing = "百炼 API Key" if not api_key else "百炼 Workspace ID"
        return _fallback(facts, "not_configured", f"尚未配置{missing}，本次只显示程序可核对的依据。")
    payload = {"model": model or DEFAULT_MODEL, "state": state, "questions": _questions()}
    request = urllib.request.Request(
        endpoint,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with opener(request, timeout=timeout) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        answers = parsed.get("answers") or {}
        overall = answers.get("overall_grip") or {}
        choice = str(overall.get("choice") or "indeterminate")
        labels = {"high": "较高", "medium": "中等", "low": "较低", "indeterminate": "暂无法判断"}
        probabilities = dict(overall.get("probabilities") or {})
        selected_probability = probabilities.get(choice)
        support = answers.get("evidence_support") or {}
        result = {
            "provider": PROVIDER,
            "model": parsed.get("model") or model,
            "status": "complete",
            "overall_grip": labels.get(choice, "暂无法判断"),
            "overall_choice": choice,
            "decision_probability": selected_probability,
            "decision_confidence": overall.get("confidence"),
            "probabilities": probabilities,
            "evidence_support_score": support.get("score"),
            "evidence_support_confidence": support.get("confidence"),
            "material_conflict_probability": (answers.get("material_conflict") or {}).get("noul"),
            "key_evidence_gap_probability": (answers.get("key_evidence_gap") or {}).get("noul"),
            "analogy_dependency_probability": (answers.get("analogy_dependency") or {}).get("noul"),
            "basis": _basis(facts, answers),
            "usage": dict(parsed.get("usage") or {}),
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "api_calls": 1,
            "decision_model_called": True,
            "controls_release": False,
        }
        return result
    except Exception as error:
        if isinstance(error, urllib.error.HTTPError):
            message = f"百炼决策评估请求失败（HTTP {error.code}），答案仍按策略输出。"
        else:
            message = f"百炼决策评估未完成（{type(error).__name__}），答案仍按策略输出。"
        result = _fallback(facts, "error", message)
        result["latency_ms"] = round((time.perf_counter() - started) * 1000, 2)
        return result


RESEARCH_ACTIONS = (
    "READ_SOURCE", "SEARCH_TEXT", "EXPAND_GRAPH", "CHECK_PRIOR_ART",
    "CONSOLIDATE", "STOP_WITH_GAPS", "UNCERTAIN",
)


def _research_action_questions(candidates: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    questions: dict[str, Any] = {}
    for index, _ in enumerate(candidates[:4], 1):
        questions[f"candidate_{index}_condition_compatibility"] = {
            "type": "score",
            "instructions": "Rate whether the cited premises and transfer conditions are compatible with this candidate.",
            "criteria": ["incompatible or unsupported", "major unknowns", "plausible with gaps", "directly compatible"],
        }
        questions[f"candidate_{index}_testability"] = {
            "type": "score",
            "instructions": "Rate whether the candidate has a discriminating prediction and a feasible falsification test.",
            "criteria": ["not testable", "vague test", "testable with missing detail", "clear discriminating test"],
        }
        questions[f"candidate_{index}_next_action"] = {
            "type": "choice",
            "instructions": "Choose the single bounded action most likely to resolve this candidate's explicit gap.",
            "criteria": {value: value.replace("_", " ").lower() for value in RESEARCH_ACTIONS},
        }
    questions["global_next_action"] = {
        "type": "choice",
        "instructions": "Choose the highest-value next action across at most four candidates. Direct literature support is not required merely for a novel hypothesis to remain testable.",
        "criteria": {value: value.replace("_", " ").lower() for value in RESEARCH_ACTIONS},
    }
    return questions


def _scoped_action(choice: str, candidate: Mapping[str, Any] | None) -> dict[str, Any]:
    choice = choice if choice in RESEARCH_ACTIONS else "UNCERTAIN"
    candidate = dict(candidate or {})
    hypothesis_id = str(candidate.get("hypothesis_id") or "")
    gaps = list(candidate.get("execution_gaps") or [])
    gap = str(gaps[0] if gaps else "verify the highest-impact premise or counterexample")
    mechanism = str(candidate.get("expected_mechanism") or "")
    intervention = str(candidate.get("intervention") or "")
    premises = list(candidate.get("premise_ids") or [])
    action = {"action": choice, "target_id": hypothesis_id, "gap": gap,
              "reason": "百炼有限选项建议；仍受程序预算和范围规则约束"}
    if choice == "READ_SOURCE":
        action.update(source_id=str(premises[0] if premises else ""), field=gap)
    elif choice == "SEARCH_TEXT":
        action["query"] = f"{mechanism} {gap} condition counterexample"
    elif choice == "EXPAND_GRAPH":
        action.update(graph_entry=mechanism or intervention,
                      path_pattern="unvisited scientific relation resolving explicit gap")
    elif choice == "CHECK_PRIOR_ART":
        action["query"] = f"{intervention} {mechanism} {candidate.get('expected_outcome') or ''}"
    return action


def choose_research_actions_with_decision_model(
    state,
    selected_hypothesis_ids: Sequence[str],
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    workspace_id: str = "",
    model: str = DEFAULT_MODEL,
    timeout: int = 90,
    opener=urllib.request.urlopen,
) -> dict[str, Any]:
    """Ask Bailian only for bounded scheduling choices (shadow by default)."""
    candidates = []
    for hypothesis_id in list(selected_hypothesis_ids)[:4]:
        hypothesis = state.hypotheses.get(hypothesis_id)
        if not hypothesis:
            continue
        candidate = {
            "hypothesis_id": hypothesis_id,
            "target": hypothesis.target, "intervention": hypothesis.intervention,
            "expected_mechanism": hypothesis.expected_mechanism,
            "expected_outcome": hypothesis.expected_outcome,
            "premise_ids": hypothesis.premise_ids,
            "execution_gaps": hypothesis.execution_gaps,
            "discriminating_predictions": hypothesis.discriminating_predictions,
            "prior_art_status": hypothesis.prior_art_status,
        }
        candidates.append(candidate)
    endpoint = decision_endpoint(base_url, workspace_id)
    if not api_key or not endpoint:
        return {"provider": PROVIDER, "status": "not_configured", "actions": [],
                "candidate_assessments": [], "api_calls": 0, "usage": {},
                "controls_schedule": False}
    compact_state = {
        "task": "Choose only among the supplied bounded research investigation actions.",
        "goal": state.run.goal,
        "candidates": candidates,
        "open_gaps": [gap for gap in state.gaps if gap.get("open", True)],
        "visited": state.visited,
        "remaining_budget": {
            "rounds": max(0, state.run.budget.investigation_rounds
                          - len({row.round_index for row in state.actions})),
            "actions": max(0, state.run.budget.investigation_rounds * state.run.budget.actions_per_round
                           - len(state.actions)),
        },
        "rules": [
            "No direct paper support is not by itself a rejection reason.",
            "Unknown graph relations are not causal facts.",
            "Same-source text and graph hits count once.",
        ],
    }
    payload = {"model": model or DEFAULT_MODEL, "state": compact_state,
               "questions": _research_action_questions(candidates)}
    request = urllib.request.Request(
        endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with opener(request, timeout=timeout) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        answers = parsed.get("answers") or {}
        global_choice = str((answers.get("global_next_action") or {}).get("choice") or "UNCERTAIN")
        assessments = []
        for index, candidate in enumerate(candidates, 1):
            choice = str((answers.get(f"candidate_{index}_next_action") or {}).get("choice") or "UNCERTAIN")
            assessments.append({
                "hypothesis_id": candidate["hypothesis_id"],
                "condition_compatibility": (answers.get(f"candidate_{index}_condition_compatibility") or {}).get("score"),
                "testability": (answers.get(f"candidate_{index}_testability") or {}).get("score"),
                "suggested_action": choice,
            })
        target = next((candidate for assessment, candidate in zip(assessments, candidates)
                       if assessment["suggested_action"] == global_choice), candidates[0] if candidates else None)
        return {
            "provider": PROVIDER, "model": parsed.get("model") or model,
            "status": "complete", "actions": [_scoped_action(global_choice, target)],
            "candidate_assessments": assessments, "global_choice": global_choice,
            "usage": dict(parsed.get("usage") or {}), "api_calls": 1,
            "latency_ms": round((time.perf_counter() - started) * 1000, 2),
            "controls_schedule": False,
        }
    except Exception as error:
        return {"provider": PROVIDER, "status": "error", "actions": [],
                "candidate_assessments": [], "api_calls": 0, "usage": {},
                "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                "error": type(error).__name__, "controls_schedule": False}


def _research_claims(answer: Mapping[str, Any]) -> list[dict[str, Any]]:
    claims = []
    for proposal in answer.get("proposals") or []:
        if not isinstance(proposal, Mapping):
            continue
        support = proposal.get("evidence_and_inference") or {}
        evidence_ids = list(support.get("source_evidence_ids") or [])
        for kind, value in (
            ("hypothesis", proposal.get("research_hypothesis")),
            ("difference", (proposal.get("existing_work_and_difference") or {}).get("difference")),
            ("new_inference", support.get("new_inference")),
            ("validation_prediction", "；".join((proposal.get("minimum_validation") or {}).get("predictions") or [])),
        ):
            if str(value or "").strip():
                claims.append({"kind": kind, "statement": str(value), "evidence_ids": evidence_ids,
                               "hypothesis_id": proposal.get("hypothesis_id")})
    return claims


def assess_research_answer_with_decision_model(
    state,
    answer: Mapping[str, Any],
    *,
    api_key: str,
    base_url: str = DEFAULT_BASE_URL,
    workspace_id: str = "",
    model: str = DEFAULT_MODEL,
    timeout: int = 90,
    opener=urllib.request.urlopen,
) -> dict[str, Any]:
    """One bounded final assessment with explicit evaluated/unassessed coverage."""
    all_claims = _research_claims(answer)
    assessed = all_claims[:12]
    unassessed = all_claims[12:]
    evidence_ids = list(dict.fromkeys(value for claim in assessed for value in claim["evidence_ids"]))
    evidence = [{"evidence_ref_id": value, "text": state.evidence[value].text[:1800],
                 "doi": state.evidence[value].doi}
                for value in evidence_ids if value in state.evidence]
    questions = {}
    for index, claim in enumerate(assessed, 1):
        questions[f"claim_{index}_support"] = {
            "type": "score",
            "instructions": f"Rate source support for this {claim['kind']} statement, distinguishing literature fact from new inference: {claim['statement']}",
            "criteria": ["unsupported", "indirect or conflicting", "supported with gaps", "directly and conditionally supported"],
        }
    questions["overall_coverage"] = {
        "type": "choice", "instructions": "Assess only the listed claims and sources; do not infer coverage for omitted claims.",
        "criteria": {"adequate":"assessed claims have usable source mapping",
                     "partial":"material gaps remain", "indeterminate":"state is insufficient"},
    }
    endpoint = decision_endpoint(base_url, workspace_id)
    coverage = {
        "total_claims": len(all_claims), "evaluated_claims": len(assessed),
        "unassessed_claims": len(unassessed),
        "evaluated_claim_kinds": [row["kind"] for row in assessed],
        "claim_limit_reason": "one final decision call with at most 13 questions",
    }
    if not api_key or not endpoint:
        return {"provider": PROVIDER, "status": "not_configured", "coverage": coverage,
                "claim_results": [], "controls_release": False, "api_calls": 0, "usage": {}}
    payload = {"model": model or DEFAULT_MODEL,
               "state": {"goal": state.run.goal, "claims": assessed, "evidence": evidence,
                         "gaps": state.gaps, "unvisited_frontiers": state.ledger.unvisited_frontiers},
               "questions": questions}
    request = urllib.request.Request(
        endpoint, data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
        method="POST",
    )
    started = time.perf_counter()
    try:
        with opener(request, timeout=timeout) as response:
            parsed = json.loads(response.read().decode("utf-8"))
        answers = parsed.get("answers") or {}
        claim_results = [{**claim,
                          "support_score": (answers.get(f"claim_{index}_support") or {}).get("score")}
                         for index, claim in enumerate(assessed, 1)]
        return {"provider": PROVIDER, "model": parsed.get("model") or model,
                "status": "complete", "coverage": coverage, "claim_results": claim_results,
                "overall_coverage": (answers.get("overall_coverage") or {}).get("choice"),
                "controls_release": False, "api_calls": 1,
                "usage": dict(parsed.get("usage") or {}),
                "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
    except Exception as error:
        return {"provider": PROVIDER, "status": "error", "coverage": coverage,
                "claim_results": [], "controls_release": False, "api_calls": 0,
                "usage": {}, "error": type(error).__name__,
                "latency_ms": round((time.perf_counter() - started) * 1000, 2)}
