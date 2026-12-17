from __future__ import annotations

import json
import math
from pathlib import Path

from .retrieval_engine_v2 import RETRIEVAL_MODES, retrieve


def load_retrieval_cases(path: str | Path) -> list[dict]:
    cases: list[dict] = []
    for line_number, raw in enumerate(Path(path).read_text(encoding="utf-8").splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        case = json.loads(line)
        if not case.get("question"):
            raise ValueError(f"Line {line_number} is missing question")
        if not case.get("relevant_chunk_ids") and not case.get("must_contain"):
            raise ValueError(
                f"Line {line_number} needs relevant_chunk_ids or must_contain"
            )
        cases.append(case)
    return cases


def _is_relevant(result: dict, case: dict) -> bool:
    relevant_ids = {str(item) for item in case.get("relevant_chunk_ids", [])}
    if relevant_ids:
        return result["chunk_id"] in relevant_ids
    text = result["text_clean"].casefold()
    return all(str(term).casefold() in text for term in case.get("must_contain", []))


def _metrics(results: list[dict], case: dict, k_values: tuple[int, ...]) -> dict:
    binary = [int(_is_relevant(result, case)) for result in results]
    relevant_total = max(1, len(set(case.get("relevant_chunk_ids", []))))
    first_rank = next((index for index, value in enumerate(binary, start=1) if value), None)
    output = {"first_relevant_rank": first_rank, "reciprocal_rank": 1 / first_rank if first_rank else 0.0}
    for k in k_values:
        values = binary[:k]
        found = sum(values)
        ideal = min(relevant_total, k)
        dcg = sum(value / math.log2(index + 2) for index, value in enumerate(values))
        idcg = sum(1 / math.log2(index + 2) for index in range(ideal))
        output[f"recall@{k}"] = min(1.0, found / relevant_total)
        output[f"precision@{k}"] = found / k
        output[f"ndcg@{k}"] = dcg / idcg if idcg else 0.0
    return output


def evaluate_retrieval(
    connection,
    questions_path: str | Path,
    modes: tuple[str, ...],
    embedder=None,
    reranker=None,
    model_id: str = "hashing-v1",
    model_revision: str = "",
    k_values: tuple[int, ...] = (5, 10, 20, 50),
    bm25_candidates: int = 100,
    dense_candidates: int = 100,
    rrf_candidates: int = 50,
    rrf_k: int = 60,
    rerank_batch_size: int = 1,
) -> dict:
    invalid = sorted(set(modes) - set(RETRIEVAL_MODES))
    if invalid:
        raise ValueError(f"Unknown modes: {', '.join(invalid)}")
    cases = load_retrieval_cases(questions_path)
    max_k = max(k_values)
    report: dict = {"question_count": len(cases), "k_values": list(k_values), "modes": {}}
    for mode in modes:
        details: list[dict] = []
        for index, case in enumerate(cases, start=1):
            result = retrieve(
                connection, case["question"], mode, embedder=embedder,
                reranker=reranker, model_id=model_id, model_revision=model_revision,
                bm25_candidates=max(bm25_candidates, max_k),
                dense_candidates=max(dense_candidates, max_k),
                rrf_candidates=max(rrf_candidates, max_k), top_k=max_k,
                rrf_k=rrf_k, rerank_batch_size=rerank_batch_size, log_query=False,
            )
            metrics = _metrics(result["results"], case, k_values)
            details.append({
                "id": case.get("id", f"q{index}"), "question": case["question"],
                **metrics, "retrieved_chunk_ids": [item["chunk_id"] for item in result["results"]],
                "latency_ms": result["latency_ms"],
            })
        aggregate: dict[str, float] = {}
        keys = ["reciprocal_rank"] + [
            f"{metric}@{k}" for k in k_values for metric in ("recall", "precision", "ndcg")
        ]
        for key in keys:
            aggregate[key] = sum(item[key] for item in details) / len(details) if details else 0.0
        aggregate["average_latency_ms"] = (
            sum(item["latency_ms"]["total"] for item in details) / len(details) if details else 0.0
        )
        report["modes"][mode] = {"metrics": aggregate, "cases": details}
    return report
