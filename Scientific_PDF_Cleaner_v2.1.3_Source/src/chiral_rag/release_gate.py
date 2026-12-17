"""Deterministic release gate for final RAG answers."""
from __future__ import annotations

import re
from typing import Any, Mapping


# Final operator policy: both evidence-grounding and scientific-correctness
# confidence must reach 90% before an answer is released.
MIN_RELEASE_CONFIDENCE = 0.90


def assess_release(
    generated: Mapping[str, Any], grounding: Mapping[str, Any], correctness: Mapping[str, Any], *,
    threshold: float = MIN_RELEASE_CONFIDENCE, question: str = "", evidence_audit=None,
) -> dict[str, Any]:
    answerability = str(generated.get("answerability") or "")
    structured = generated.get("structured_response") or {}
    design_completeness = structured.get("design_completeness") or {}
    is_design = structured.get("task_type") == "synthesis_design"
    grounding_confidence = float(grounding.get("confidence") or 0.0)
    correctness_confidence = float(correctness.get("confidence") or 0.0)
    checks = {
        "question_is_well_formed": not (
            re.search(r"\bwhich of (?:the )?following\b|以下哪", question, re.IGNORECASE)
            and not re.search(r"(?:^|\s)[A-D][\).:]|[①②③④]|选项\s*[A-D]", question)
        ),
        "answerability_supported": (bool(evidence_audit.get('evidence_sufficient'))
            and bool(evidence_audit.get('grounding_valid'))
            and not evidence_audit.get('conflicts')) if evidence_audit is not None else answerability == "supported",
        "grounding_all_supported": bool(grounding.get("all_supported")),
        "grounding_confidence_at_least_threshold": grounding_confidence >= threshold,
        "correctness_verdict_correct": correctness.get("verdict") == "correct",
        "correctness_confidence_at_least_threshold": correctness_confidence >= threshold,
        "structured_grounding_valid": bool(generated.get("grounding_valid")),
        "synthesis_design_complete": (not is_design) or float(design_completeness.get("score") or 0.0) >= 1.0,
    }
    content = correctness.get('content_review')
    if content is not None:
        checks['content_units_reviewed'] = bool(content.get('complete'))
        checks['no_content_mixing_or_formula_error'] = not content.get('hard_errors')
    return {
        "released": all(checks.values()), "threshold": threshold, "checks": checks,
        "grounding_confidence": grounding_confidence,
        "correctness_confidence": correctness_confidence,
    }


def force_refusal(generated: Mapping[str, Any], reason: str) -> dict[str, Any]:
    result = dict(generated)
    structured = dict(result.get("structured_response") or {})
    missing = list(structured.get("missing_information") or [])
    if reason and reason not in missing:
        missing.append(reason)
    text = "当前答案未通过证据支持、内容正确性或合成方案完整性校验，系统拒绝输出未经充分验证的答案。"
    structured.update({"answerability": "insufficient", "answer": text,
                       "claims": [], "chemical_facts": [], "missing_information": missing})
    result.update({"text": text, "answerability": "insufficient", "insufficient_evidence": True,
                   "citation_ids": [], "structured_response": structured, "released": False})
    return result
