"""AI-first preparation of a small, high-information expert review queue."""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


LABEL_MEANINGS = {
    "TP": "grounded_correct",
    "TN": "grounded_incorrect",
    "FP": "ungrounded_correct",
    "FN": "ungrounded_incorrect",
}
REVIEW_STATUSES = {"partial", "conflicting", "cannot_determine", "missing"}
HIGH_RISK_TASKS = {"synthesis_conditions"}
NUMBER_UNIT = re.compile(
    r"(?<![\w.])[-+]?\d+(?:\.\d+)?(?:\s*(?:%|°C|K|h|min|s|nm|µm|μm|mM|M|mol|mL|µL|μL|mg|g|rpm|mV))?",
    re.IGNORECASE,
)


def classify_tfpn(evidence_status: str, correctness: str) -> str | None:
    """Combine the project's two independent axes into its four-cell label."""
    grounded = evidence_status == "grounded"
    ungrounded = evidence_status == "unsupported"
    correct = correctness == "correct"
    incorrect = correctness == "incorrect"
    if grounded and correct:
        return "TP"
    if grounded and incorrect:
        return "TN"
    if ungrounded and correct:
        return "FP"
    if ungrounded and incorrect:
        return "FN"
    return None


def majority(values: Iterable[str]) -> tuple[str | None, float]:
    cleaned = [str(value) for value in values if value is not None and str(value)]
    if not cleaned:
        return None, 0.0
    counts = Counter(cleaned)
    value, count = counts.most_common(1)[0]
    return value, count / len(cleaned)


def deterministic_checks(case: Mapping[str, Any]) -> list[str]:
    """Find inexpensive exact mismatches before asking an expert or judge."""
    flags: list[str] = []
    evidence_text = " ".join(
        str(item.get("text") or item.get("text_clean") or "")
        for item in case.get("evidence") or [] if isinstance(item, Mapping)
    ).casefold()
    answer = str(case.get("candidate_answer") or case.get("gold_answer") or "").casefold()
    allowed_ids = {str(item.get("evidence_id")) for item in case.get("evidence") or []
                   if isinstance(item, Mapping) and item.get("evidence_id")}
    cited_ids = {str(value) for value in case.get("candidate_evidence_ids") or []}
    if cited_ids - allowed_ids:
        flags.append("invented_evidence_id")
    if not cited_ids and str(case.get("expected_answerability")) == "supported":
        flags.append("missing_citation")
    for value in case.get("expected_fact_values") or []:
        normalized = str(value).casefold().strip()
        if normalized and normalized not in evidence_text:
            flags.append(f"expected_value_not_in_evidence:{value}")
    answer_numbers = set(NUMBER_UNIT.findall(answer))
    evidence_numbers = set(NUMBER_UNIT.findall(evidence_text))
    if answer_numbers - evidence_numbers:
        flags.append("answer_number_or_unit_not_in_evidence")
    if not evidence_text.strip():
        flags.append("empty_evidence")
    return sorted(set(flags))


def aggregate_case(case: Mapping[str, Any]) -> dict[str, Any]:
    """Aggregate repeated grounding/correctness judge outputs and route review."""
    result = dict(case)
    evaluations = [item for item in case.get("ai_evaluations") or [] if isinstance(item, Mapping)]
    grounding_runs = [item for item in evaluations if item.get("judge") == "grounding"]
    correctness_runs = [item for item in evaluations if item.get("judge") == "correctness"]
    evidence_status, grounding_agreement = majority(
        str(item.get("evidence_status") or "") for item in grounding_runs
    )
    correctness, correctness_agreement = majority(
        str(item.get("correctness") or "") for item in correctness_runs
    )
    label = classify_tfpn(str(evidence_status), str(correctness))
    confidence = round(min(grounding_agreement, correctness_agreement), 6)
    flags = deterministic_checks(case)
    reasons: list[str] = []
    if len(grounding_runs) < 3 or len(correctness_runs) < 3:
        reasons.append("fewer_than_three_evaluations")
    if grounding_agreement < 1.0:
        reasons.append("grounding_judge_disagreement")
    if correctness_agreement < 1.0:
        reasons.append("correctness_judge_disagreement")
    if evidence_status in REVIEW_STATUSES or correctness in REVIEW_STATUSES or label is None:
        reasons.append("ambiguous_ai_label")
    if flags:
        reasons.append("deterministic_rule_flag")
    if (str(case.get("task_type")) in HIGH_RISK_TASKS
            and (label != "TP" or flags or confidence < 1.0)):
        reasons.append("high_risk_synthesis_case")
    quality = str(case.get("document_quality") or "normal")
    question_text = str(case.get("question") or "")
    depends_on_si = bool(re.search(
        r"(?:\bSI\b|supplementary information|supporting information|补充信息|补充材料)",
        question_text, re.IGNORECASE,
    ))
    if quality == "very_short_text" or (quality == "si_not_imported" and depends_on_si):
        reasons.append("document_quality_issue")
    auto_accepted = not reasons and confidence >= 0.9
    result.update({
        "ai_evidence_status": evidence_status,
        "ai_correctness": correctness,
        "ai_label": label,
        "ai_confidence": confidence,
        "rule_flags": flags,
        "review_reasons": reasons,
        "review_route": "auto_accept" if auto_accepted else "expert_review",
        "label_meaning": LABEL_MEANINGS.get(label),
    })
    return result


def select_review_sets(
    cases: Sequence[Mapping[str, Any]], *, calibration_per_label: int = 12,
    audit_total: int = 20, max_disputes: int = 32,
) -> dict[str, list[dict[str, Any]]]:
    """Create calibration, dispute, and stratified audit queues deterministically."""
    materialized = [dict(item) for item in cases]
    calibration: list[dict[str, Any]] = []
    calibration_ids: set[str] = set()
    by_label: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for item in materialized:
        selection_label = item.get("ai_label")
        if selection_label not in LABEL_MEANINGS:
            selection_label = item.get("intended_cell")
        if selection_label in LABEL_MEANINGS:
            prepared = dict(item)
            prepared["calibration_selection_label"] = selection_label
            by_label[str(selection_label)].append(prepared)
    for label in LABEL_MEANINGS:
        ranked = sorted(
            by_label[label],
            key=lambda item: (
                item.get("review_route") != "expert_review",
                -len(item.get("review_reasons") or []),
                str(item.get("case_id")),
            ),
        )
        for item in ranked[:calibration_per_label]:
            calibration.append(item)
            calibration_ids.add(str(item.get("case_id")))
        if len(ranked) < calibration_per_label:
            needed = calibration_per_label - len(ranked)
            sources = sorted(
                (item for item in materialized if item.get("ai_label") == "TP"),
                key=lambda item: str(item.get("case_id")),
            )
            for index, source in enumerate(sources[:needed], 1):
                variant = _calibration_variant(source, label, index)
                calibration.append(variant)
    disputes_all = [
        item for item in materialized
        if item.get("review_route") == "expert_review"
        and str(item.get("case_id")) not in calibration_ids
    ]
    disputes_all.sort(key=lambda item: (
        "deterministic_rule_flag" not in (item.get("review_reasons") or []),
        "ambiguous_ai_label" not in (item.get("review_reasons") or []),
        "high_risk_synthesis_case" not in (item.get("review_reasons") or []),
        -len(item.get("review_reasons") or []),
        str(item.get("case_id")),
    ))
    disputes = disputes_all[:max_disputes]
    deferred = disputes_all[max_disputes:]
    auto = [item for item in materialized if item.get("review_route") == "auto_accept"]
    audit: list[dict[str, Any]] = []
    quota = max(1, audit_total // len(LABEL_MEANINGS))
    for label in LABEL_MEANINGS:
        eligible = sorted(
            (item for item in auto if item.get("ai_label") == label),
            key=lambda item: str(item.get("case_id")),
        )
        audit.extend(eligible[:quota])
    if len(audit) < audit_total:
        used = {str(item.get("case_id")) for item in audit}
        remaining = [
            item for item in sorted(auto, key=lambda x: str(x.get("case_id")))
            if str(item.get("case_id")) not in used
        ]
        audit.extend(remaining[:audit_total - len(audit)])
    return {"calibration": calibration, "disputes": disputes,
            "audit": audit[:audit_total], "deferred": deferred}


def _calibration_variant(source: Mapping[str, Any], label: str, index: int) -> dict[str, Any]:
    """Create explicit adversarial controls when a rare class is undersupplied."""
    variant = dict(source)
    variant["case_id"] = f"{source.get('case_id')}_control_{label}_{index}"
    variant["calibration_selection_label"] = label
    variant["calibration_synthetic_control"] = True
    variant["calibration_source_case_id"] = source.get("case_id")
    variant["review_route"] = "expert_review"
    variant["review_reasons"] = ["balanced_adversarial_calibration_control"]
    variant["ai_label"] = label
    variant["label_meaning"] = LABEL_MEANINGS[label]
    answer = str(source.get("candidate_answer") or "")
    if label in {"FP", "FN"}:
        variant["candidate_evidence_ids"] = []
    if label in {"TN", "FN"}:
        match = NUMBER_UNIT.search(answer)
        if match:
            token = match.group(0)
            number = re.search(r"[-+]?\d+(?:\.\d+)?", token)
            if number:
                original = float(number.group(0))
                changed = original + 1 if original == 0 else original * 1.5
                replacement = token.replace(number.group(0), f"{changed:g}", 1)
                answer = answer[:match.start()] + replacement + answer[match.end():]
        else:
            answer = answer.rstrip("。") + "；并且该材料的该项数值为0。"
        variant["candidate_answer"] = answer
    return variant


def write_jsonl(path: str | Path, rows: Iterable[Mapping[str, Any]]) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    content = "".join(json.dumps(dict(row), ensure_ascii=False) + "\n" for row in rows)
    target.write_text(content, encoding="utf-8")
