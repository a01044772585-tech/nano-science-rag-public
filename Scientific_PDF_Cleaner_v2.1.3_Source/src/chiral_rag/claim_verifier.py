"""Post-generation claim verification and conservative hallucination repair."""
from __future__ import annotations
from .runtime_audit import deepseek_open

import json
import urllib.request
from pathlib import Path
from typing import Any, Mapping, Sequence

from .agentic_llm import _call_json
from .generator import DEFAULT_BASE_URL


VERIFIER_PROMPT_ID = "nano-post-answer-verifier-v0.1"
VERIFIER_PROMPT_PATH = Path("data/prompt_optimization/verifier_prompt/active.json")

VERIFIER_PROMPT = """你是纳米科研 RAG 的回答后证据核验器，不回答用户问题。
逐条检查草稿 claim 是否被其引用的证据直接支持，并核对 support_chain 中每个中间事实。数值、单位、材料/样品、实验阶段、因果关系和 DOI 必须全部一致；多跳链任一步无证据时，依赖该步的最终 claim 判 unsupported。只支持其中一部分也判 unsupported。证据相互矛盾则判 conflicting。
以该 claim 引用的全部 evidence_ids 的信息并集判断：不同切块可分别支持同一复合步骤的不同子项，不要求每一个证据编号单独重复整条 claim，也不要求多个原文条款必须写在同一句话里。只要每个子项都由至少一条所引证据直接覆盖，且它们属于同一材料/样品/DOI和兼容实验阶段，即可判 supported。
完整性只相对于用户明确要求和论文实际工艺；不得额外要求用户未询问的产率、作者元数据、干燥步骤或并不存在的验收指标。
不得使用模型记忆，不得因为陈述看似合理就判 supported，不得创建输入中不存在的 evidence_id。
对 unsupported/conflicting claim 给出适合再次检索的 repair_query。只输出 JSON：
{"claims":[{"claim_index":0,"verdict":"supported|unsupported|conflicting","evidence_ids":["E1"],"reason":"简短原因","repair_query":"定向检索式或空字符串"}],"all_supported":false,"prompt_id":"nano-post-answer-verifier-v0.1"}
"""
CONFIDENCE_REQUIREMENT = """
附加强制要求：每个claim必须输出 confidence（0到1）。只有对象、属性、数值、单位、条件和实验阶段被其全部引用证据的并集直接覆盖且无冲突时，confidence才允许大于等于0.90。输出格式中的每个claim为：
必须先核对问题指向的样品、平台、步骤和实验阶段；同一论文中另一个对象的证据不能支持当前claim。列表题必须覆盖全部必要项；真假题的总判定与解释不得互相矛盾。
{"claim_index":0,"verdict":"supported|unsupported|conflicting","confidence":0.0,"evidence_ids":["E1"],"reason":"简短原因","repair_query":"定向检索式或空字符串"}
""".strip()

TRANSFER_EVIDENCE_REQUIREMENT = """
证据角色强制规则：evidence_role 只是检索候选标签，不是支持等级。无论来自哪一通道，都按原文中的材料/样品/条件核对 claim；不得因为类比标签拒绝实际直接支持目标事实的原文，也不得因为 direct 标签接受别的体系。原文只支持其他体系时，只能支持有明确迁移依据、差异和验证要求的类比建议。
""".strip()


def _with_confidence_requirement(prompt: str) -> str:
    result = prompt if "每个claim必须输出 confidence" in prompt else prompt + "\n\n" + CONFIDENCE_REQUIREMENT
    return result if "证据角色强制规则" in result else result + "\n\n" + TRANSFER_EVIDENCE_REQUIREMENT


def load_verifier_prompt(project_root: str | Path | None) -> tuple[str, str]:
    if project_root is None:
        return VERIFIER_PROMPT_ID, _with_confidence_requirement(VERIFIER_PROMPT)
    path = Path(project_root) / VERIFIER_PROMPT_PATH
    if path.exists():
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            prompt_id = str(payload.get("prompt_id") or "").strip()
            system_prompt = str(payload.get("system_prompt") or "").strip()
            if prompt_id and system_prompt:
                return prompt_id, _with_confidence_requirement(system_prompt)
        except (OSError, ValueError, TypeError):
            pass
    return VERIFIER_PROMPT_ID, _with_confidence_requirement(VERIFIER_PROMPT)


def _verification_input(question: str, generated: Mapping[str, Any], evidence: Sequence[Mapping[str, Any]]) -> str:
    structured = generated.get("structured_response") or {}
    claims = structured.get("claims") or []
    support_chain = structured.get("support_chain") or []
    evidence_rows = []
    for index, item in enumerate(evidence, 1):
        evidence_rows.append({
            "evidence_id": f"E{index}", "doi": item.get("doi"),
            "document_role": item.get("document_role"),
            "section_path": item.get("section_path"),
            "evidence_role": item.get("evidence_role"),
            "retrieval_lanes": item.get("retrieval_lanes"),
            "text": item.get("text_clean") or item.get("text") or "",
        })
    return json.dumps({"question": question, "claims": claims,
                       "support_chain": support_chain, "evidence": evidence_rows}, ensure_ascii=False)


def verify_generated_answer(
    question: str, generated: Mapping[str, Any], evidence: Sequence[Mapping[str, Any]], *,
    api_key: str, base_url: str = DEFAULT_BASE_URL, timeout: int = 120, opener=None,
    project_root: str | Path | None = None,
) -> dict[str, Any]:
    original_claims = (generated.get("structured_response") or {}).get("claims") or []
    if not generated.get("grounding_valid") or not original_claims:
        return {"claims": [], "all_supported": bool(generated.get("grounding_valid")),
                "repair_queries": [], "prompt_id": VERIFIER_PROMPT_ID,
                "llm_called": False, "usage": {}, "latency_ms": 0.0}
    kwargs = {"opener": opener or deepseek_open}
    prompt_id, verifier_prompt = load_verifier_prompt(project_root)
    parsed, meta = _call_json(
        verifier_prompt, _verification_input(question, generated, evidence),
        api_key=api_key, base_url=base_url, timeout=timeout,
        max_tokens=min(6000, max(2200, len(original_claims) * 320)), **kwargs,
    )
    allowed_ids = {f"E{index}" for index in range(1, len(evidence) + 1)}
    by_index: dict[int, dict[str, Any]] = {}
    for item in parsed.get("claims") or []:
        if not isinstance(item, Mapping):
            continue
        try:
            index = int(item.get("claim_index"))
        except (TypeError, ValueError):
            continue
        if not 0 <= index < len(original_claims):
            continue
        verdict = str(item.get("verdict", "unsupported")).lower()
        if verdict not in {"supported", "unsupported", "conflicting"}:
            verdict = "unsupported"
        try:
            confidence = min(1.0, max(0.0, float(item.get("confidence") or 0.0)))
        except (TypeError, ValueError):
            confidence = 0.0
        by_index[index] = {
            "claim_index": index, "verdict": verdict,
            "evidence_ids": [str(v) for v in item.get("evidence_ids") or [] if str(v) in allowed_ids],
            "reason": str(item.get("reason") or "").strip(),
            "repair_query": str(item.get("repair_query") or "").strip(),
            "confidence": confidence,
        }
    verdicts = [by_index.get(index, {
        "claim_index": index, "verdict": "unsupported", "evidence_ids": [],
        "reason": "核验器未返回该 claim", "repair_query": claim.get("statement", ""),
    }) for index, claim in enumerate(original_claims)]
    repair_queries = []
    for item in verdicts:
        query = item["repair_query"]
        if item["verdict"] != "supported" and query and query not in repair_queries:
            repair_queries.append(query)
    confidence = min((float(item.get("confidence") or 0.0) for item in verdicts), default=0.0)
    return {"claims": verdicts, "confidence": confidence,
            "all_supported": all(item["verdict"] == "supported" for item in verdicts),
            "repair_queries": repair_queries[:3], "prompt_id": prompt_id,
            "llm_called": True, **meta}


def apply_verification_gate(generated: Mapping[str, Any], verification: Mapping[str, Any]) -> dict[str, Any]:
    """Remove claims that remain unsupported after the repair attempt."""
    result = dict(generated)
    structured = dict(result.get("structured_response") or {})
    claims = list(structured.get("claims") or [])
    verdicts = {int(v["claim_index"]): v for v in verification.get("claims") or []}
    kept = [claim for index, claim in enumerate(claims) if verdicts.get(index, {}).get("verdict") == "supported"]
    removed = [claim for index, claim in enumerate(claims) if verdicts.get(index, {}).get("verdict") != "supported"]
    if not removed:
        result["post_verification"] = dict(verification)
        result["hallucination_repaired"] = False
        result["removed_claim_count"] = 0
        return result
    missing = list(structured.get("missing_information") or [])
    missing.extend(f"第{index}条草稿结论未找到充分证据，已移除" for index in range(1, len(removed) + 1))
    structured.update({"claims": kept, "answerability": "insufficient", "missing_information": missing,
                       "answer": "仅保留下列通过逐条证据核验的结论；其余内容因证据不足已被系统移除。"})
    lines = [structured["answer"]]
    citation_ids = []
    for claim in kept:
        ids = [str(v) for v in claim.get("evidence_ids") or []]
        citation_ids.extend(v for v in ids if v not in citation_ids)
        lines.append(f"- {claim.get('statement', '')} " + "".join(f"[{v}]" for v in ids))
    lines.append("缺失信息：")
    lines.extend(f"- {item}" for item in missing)
    result.update({"text": "\n".join(lines), "answerability": "insufficient",
                   "insufficient_evidence": True, "citation_ids": citation_ids,
                   "structured_response": structured, "post_verification": dict(verification),
                   "hallucination_repaired": True, "removed_claim_count": len(removed)})
    return result


def summarize_hallucination_repair(
    first_verification: Mapping[str, Any],
    final_verification: Mapping[str, Any],
    gated_answer: Mapping[str, Any], *,
    targeted_retrieval_attempted: bool,
    added_evidence_count: int,
    regeneration_performed: bool,
) -> dict[str, Any]:
    """Describe capture, optimization, and safe fallback as separate events."""
    first_claims = list(first_verification.get("claims") or [])
    captured_claim_count = sum(
        str(item.get("verdict")) != "supported" for item in first_claims
    )
    detected = not bool(first_verification.get("all_supported"))
    final_all_supported = bool(final_verification.get("all_supported"))
    removed_claim_count = int(gated_answer.get("removed_claim_count") or 0)
    optimization_success = bool(
        detected and regeneration_performed and final_all_supported
    )
    sanitized_by_removal = bool(detected and removed_claim_count > 0)
    repair_success = bool(optimization_success or sanitized_by_removal)
    if not detected:
        status = "not_detected"
    elif optimization_success:
        status = "optimized_and_verified"
    elif sanitized_by_removal:
        status = "unsupported_claims_removed"
    else:
        status = "captured_but_unresolved"
    return {
        "detected": detected,
        "captured_claim_count": captured_claim_count,
        "targeted_retrieval_attempted": targeted_retrieval_attempted,
        "added_evidence_count": added_evidence_count,
        "regeneration_performed": regeneration_performed,
        "optimization_success": optimization_success,
        "sanitized_by_removal": sanitized_by_removal,
        "repair_success": repair_success,
        "status": status,
        "final_all_supported": final_all_supported,
        "removed_claim_count": removed_claim_count,
    }


def rag_evidence_metrics(
    tp: int, tn: int, fp: int, fn: int, *,
    hallucinations_captured: int | None = None,
    hallucinations_missed: int | None = None,
) -> dict[str, Any]:
    """Score the project's evidence/correctness four-cell taxonomy.

    The letter pairs are project-specific and are deliberately *not* the
    conventional classification confusion matrix:

    - T = grounded by a citation that actually supports the claim
    - F = ungrounded/hallucinated
    - P = factually correct
    - N = factually incorrect

    Consequently TP is grounded-correct, TN grounded-incorrect, FP
    ungrounded-correct, and FN ungrounded-incorrect.  Hallucination capture is
    a separate detector metric and cannot be inferred from these four cells.
    """
    values = [tp, tn, fp, fn]
    if any(not isinstance(v, int) or v < 0 for v in values):
        raise ValueError("TP/TN/FP/FN 必须是非负整数")
    detector_values = [hallucinations_captured, hallucinations_missed]
    if any(v is not None and (not isinstance(v, int) or v < 0) for v in detector_values):
        raise ValueError("捕获/漏检数量必须是非负整数或 null")
    total = sum(values)
    ratio = lambda n, d: None if not d else round(n / d, 6)
    capture_rate = None
    if hallucinations_captured is not None and hallucinations_missed is not None:
        capture_rate = ratio(
            hallucinations_captured,
            hallucinations_captured + hallucinations_missed,
        )
    return {
        "taxonomy": "T=grounded citation, F=hallucination, P=correct, N=incorrect",
        "tp": tp, "tn": tn, "fp": fp, "fn": fn, "total": total,
        "cells": {
            "TP": {"meaning": "grounded_correct", "count": tp},
            "TN": {"meaning": "grounded_incorrect", "count": tn},
            "FP": {"meaning": "ungrounded_correct", "count": fp},
            "FN": {"meaning": "ungrounded_incorrect", "count": fn},
        },
        "surface_accuracy": ratio(tp + fp, total),
        "grounded_correct_rate": ratio(tp, total),
        "grounded_precision": ratio(tp, tp + tn),
        "hallucination_rate": ratio(fp + fn, total),
        "incorrect_hallucination_rate": ratio(fn, total),
        "hallucination_capture_rate": capture_rate,
        "hallucination_detector": {
            "captured": hallucinations_captured,
            "missed": hallucinations_missed,
            "note": "捕获率需要独立的人工幻觉真值与系统报警结果，不能由 TP/TN/FP/FN 推导。",
        },
    }


def qautoeval_metrics(
    tp: int, tn: int, fp: int, fn: int, *,
    hallucinations_captured: int | None = None,
    hallucinations_missed: int | None = None,
) -> dict[str, Any]:
    """Backward-compatible entry point using the project's T/F/P/N meaning."""
    return rag_evidence_metrics(
        tp, tn, fp, fn,
        hallucinations_captured=hallucinations_captured,
        hallucinations_missed=hallucinations_missed,
    )
