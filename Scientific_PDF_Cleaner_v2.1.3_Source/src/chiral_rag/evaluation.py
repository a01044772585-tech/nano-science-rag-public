from __future__ import annotations

import json
from pathlib import Path

from .database import connect
from .retrieval import hybrid_search
from .research_evaluation import (
    blind_review_summary, hard_regression_summary, load_research_cases,
    performance_summary, quality_gate, run_research_benchmark,
    validate_research_case_set,
)


def _load_cases(path: str | Path) -> list[dict]:
    cases: list[dict] = []
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        case = json.loads(line)
        if not case.get("question") or not case.get("must_contain"):
            raise ValueError(f"Line {line_number} must contain question and must_contain")
        cases.append(case)
    return cases


def _matches(result, case: dict) -> bool:
    text = result.text.casefold()
    terms = [str(term).casefold() for term in case["must_contain"]]
    if not all(term in text for term in terms):
        return False
    title = str(case.get("title_contains", "")).casefold()
    section = str(case.get("section_contains", "")).casefold()
    return (not title or title in result.title.casefold()) and (
        not section or section in " > ".join(result.section_path).casefold()
    )


def evaluate_file(
    db_path: str | Path,
    questions_path: str | Path,
    version: str = "abstract_guided-v1",
    k: int = 5,
) -> dict:
    cases = _load_cases(questions_path)
    connection = connect(db_path)
    details: list[dict] = []
    reciprocal_ranks: list[float] = []
    try:
        for index, case in enumerate(cases, start=1):
            results = hybrid_search(connection, case["question"], version=version, limit=k)
            matching_rank = next((rank for rank, result in enumerate(results, start=1) if _matches(result, case)), None)
            reciprocal_rank = 1.0 / matching_rank if matching_rank else 0.0
            reciprocal_ranks.append(reciprocal_rank)
            details.append({
                "id": case.get("id", f"q{index}"),
                "question": case["question"],
                "hit": matching_rank is not None,
                "rank": matching_rank,
                "reciprocal_rank": reciprocal_rank,
                "retrieved_child_ids": [result.child_id for result in results],
            })
    finally:
        connection.close()
    total = len(details)
    return {
        "version": version,
        "k": k,
        "question_count": total,
        f"hit@{k}": sum(item["hit"] for item in details) / total if total else 0.0,
        "mrr": sum(reciprocal_ranks) / total if total else 0.0,
        "cases": details,
    }
