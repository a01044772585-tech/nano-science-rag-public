from __future__ import annotations

from collections import Counter
from typing import Any, Iterable, Mapping


def answerability_decision_label(human_answerable: bool, system_answerability: str) -> str:
    """Label answer/refusal behavior without reusing the project's TP/TN/FP/FN.

    TP/TN/FP/FN are reserved for the project's two axes: T/F denotes grounded
    citation versus hallucination, and P/N denotes correct versus incorrect.
    """
    system_answers = system_answerability == "supported"
    if human_answerable and system_answers:
        return "answerable_answered"
    if not human_answerable and system_answers:
        return "unanswerable_answered"
    if not human_answerable and not system_answers:
        return "unanswerable_refused"
    return "answerable_refused"


def qautoeval_refusal_label(human_answerable: bool, system_answerability: str) -> str:
    """Compatibility alias returning explicit answerability labels, not TP etc."""
    return answerability_decision_label(human_answerable, system_answerability)


def summarize_qautoeval(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    labels = [
        qautoeval_refusal_label(bool(row["human_answerable"]), str(row["system_answerability"]))
        for row in rows
    ]
    counts = Counter(labels)
    total = len(labels)
    aa = counts["answerable_answered"]
    ua = counts["unanswerable_answered"]
    ur = counts["unanswerable_refused"]
    ar = counts["answerable_refused"]
    safe_div = lambda a, b: a / b if b else 0.0
    return {
        "counts": {
            key: counts[key] for key in (
                "answerable_answered", "unanswerable_answered",
                "unanswerable_refused", "answerable_refused",
            )
        },
        "total": total,
        "answerability_accuracy": safe_div(aa + ur, total),
        "answer_precision": safe_div(aa, aa + ua),
        "answer_recall": safe_div(aa, aa + ar),
        "refusal_specificity": safe_div(ur, ur + ua),
        "false_answer_rate": safe_div(ua, ua + ur),
        "false_refusal_rate": safe_div(ar, ar + aa),
        "ground_truth": "human_annotation_required",
        "note": "可回答性使用文字类别；TP/TN/FP/FN 仅保留给引用依据×内容正误四格。",
    }


def summarize_single_vs_multihop(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    groups: dict[str, list[Mapping[str, Any]]] = {"single_hop": [], "multi_hop": []}
    for row in rows:
        kind = str(row.get("human_hop_type", ""))
        if kind in groups:
            groups[kind].append(row)
    output: dict[str, Any] = {}
    for kind, values in groups.items():
        route_correct = sum(str(row.get("system_route")) == kind for row in values)
        output[kind] = {
            "n": len(values),
            "route_accuracy": route_correct / len(values) if values else 0.0,
            "refusal": summarize_qautoeval(values),
        }
    return output


def summarize_six_cell_taxonomy(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Stratify evaluation into 3 question types x 2 hop types.

    Macro averages prevent an easy or overrepresented class from hiding weak
    multi-hop/true-false performance. Human labels remain authoritative.
    """
    question_types = ("factual", "reasoning", "true_false")
    hop_types = ("single_hop", "multi_hop")
    materialized = list(rows)
    cells: dict[str, Any] = {}
    accuracies = []
    for hop_type in hop_types:
        for question_type in question_types:
            key = f"{hop_type}:{question_type}"
            values = [row for row in materialized
                      if str(row.get("human_hop_type")) == hop_type
                      and str(row.get("human_question_type")) == question_type]
            refusal = summarize_qautoeval(values)
            factual_correct = [bool(row.get("factual_correct")) for row in values
                               if row.get("factual_correct") is not None]
            citation_correct = [bool(row.get("citation_correct")) for row in values
                                if row.get("citation_correct") is not None]
            cell = {
                "n": len(values), "refusal": refusal,
                "factual_accuracy": sum(factual_correct) / len(factual_correct) if factual_correct else None,
                "citation_accuracy": sum(citation_correct) / len(citation_correct) if citation_correct else None,
            }
            cells[key] = cell
            if values:
                accuracies.append(refusal["answerability_accuracy"])
    return {"cells": cells,
            "macro_answerability_accuracy": sum(accuracies) / len(accuracies) if accuracies else 0.0,
            "note": "每格需报告样本数；冻结测试集按DOI隔离，空格不参与宏平均。"}
