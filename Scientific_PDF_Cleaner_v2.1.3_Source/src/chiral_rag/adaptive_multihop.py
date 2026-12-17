from __future__ import annotations

import itertools
import json
import re
import statistics
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence


@dataclass(frozen=True)
class MultiHopConfig:
    calibrated: bool = False
    routing_top_k: int = 8
    topk_median_threshold: float | None = None
    bm25_dense_overlap_threshold: float = 0.20
    agreement_top_n: int = 5
    minimum_entity_coverage: float = 1.0
    unresolved_relation_threshold: int = 2
    max_hops: int = 3
    per_hop_top_k: int = 8
    max_final_evidence: int = 12


DEFAULT_CONFIG = MultiHopConfig()
_LATIN_ENTITY = re.compile(r"(?<![A-Za-z0-9])(?:[A-Z][A-Za-z0-9]*(?:[-+/−–][A-Za-z0-9]+)*|[A-Za-z]+\d+[A-Za-z0-9+−-]*)(?![A-Za-z0-9])")
_CHINESE_NANO_ENTITY = re.compile(
    r"[\u4e00-\u9fffA-Za-z0-9+−-]{1,12}(?:纳米颗粒|纳米棒|纳米片|纳米线|量子点|电位|产率|晶相|形貌|尺寸)"
)
_CROSS_SCOPE = re.compile(r"跨论文|不同论文|跨章节|不同章节|跨表格|不同表格|正文.{0,5}SI|SI.{0,5}正文|比较|对比|关联|关系|共同|分别")
_RELATION_WORDS = re.compile(r"关系|关联|影响|导致|比较|对比|分别|之间|与|和|及")
_STOP_ENTITIES = {"DOI", "MAIN", "TEXT", "TABLE", "PDF", "SI", "RAG", "LLM", "BM25"}


def load_config(path: str | Path | None) -> MultiHopConfig:
    if path is None or not Path(path).exists():
        return DEFAULT_CONFIG
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    allowed = set(MultiHopConfig.__dataclass_fields__)
    return MultiHopConfig(**{key: value for key, value in raw.items() if key in allowed})


def extract_question_entities(question: str) -> list[str]:
    values: list[str] = []
    for match in itertools.chain(_LATIN_ENTITY.finditer(question), _CHINESE_NANO_ENTITY.finditer(question)):
        value = match.group(0).strip("，。？?、:：()（）[] ")
        if len(value) < 2 or value.upper() in _STOP_ENTITIES or value in values:
            continue
        values.append(value)
    return values[:12]


def _contains(text: str, entity: str) -> bool:
    compact_text = re.sub(r"\s+", "", text).casefold()
    compact_entity = re.sub(r"\s+", "", entity).casefold()
    return compact_entity in compact_text


def _entity_stats(entities: Sequence[str], evidence: Sequence[Mapping[str, Any]]) -> tuple[float, float, list[str]]:
    if not entities:
        return 1.0, 1.0, []
    per_chunk = []
    aggregate_hits: set[str] = set()
    for item in evidence:
        text = str(item.get("text_clean") or item.get("text") or "")
        hits = {entity for entity in entities if _contains(text, entity)}
        per_chunk.append(len(hits) / len(entities))
        aggregate_hits.update(hits)
    uncovered = [entity for entity in entities if entity not in aggregate_hits]
    return max(per_chunk, default=0.0), len(aggregate_hits) / len(entities), uncovered


def _retrieval_agreement(evidence: Sequence[Mapping[str, Any]], top_n: int) -> dict[str, Any]:
    bm25 = {
        str(item.get("chunk_id")) for item in evidence
        if isinstance(item.get("bm25_rank"), int) and item["bm25_rank"] <= top_n
    }
    dense = {
        str(item.get("chunk_id")) for item in evidence
        if isinstance(item.get("dense_rank"), int) and item["dense_rank"] <= top_n
    }
    union = bm25 | dense
    overlap = len(bm25 & dense) / len(union) if union else 1.0
    bm25_top = min(
        (item for item in evidence if isinstance(item.get("bm25_rank"), int)),
        key=lambda item: item["bm25_rank"], default=None,
    )
    dense_top = min(
        (item for item in evidence if isinstance(item.get("dense_rank"), int)),
        key=lambda item: item["dense_rank"], default=None,
    )
    return {
        "overlap": round(overlap, 6),
        "bm25_top_chunk": bm25_top.get("chunk_id") if bm25_top else None,
        "dense_top_chunk": dense_top.get("chunk_id") if dense_top else None,
        "top1_mismatch": bool(bm25_top and dense_top and bm25_top.get("chunk_id") != dense_top.get("chunk_id")),
    }


def _unresolved_relations(question: str, entities: Sequence[str], evidence: Sequence[Mapping[str, Any]]) -> int:
    if len(entities) < 2 or not _RELATION_WORDS.search(question):
        return 0
    texts = [str(item.get("text_clean") or item.get("text") or "") for item in evidence]
    return sum(
        1 for left, right in itertools.combinations(entities, 2)
        if not any(_contains(text, left) and _contains(text, right) for text in texts)
    )


def analyze_single_hop(
    question: str,
    retrieval_report: Mapping[str, Any],
    generated: Mapping[str, Any],
    config: MultiHopConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    evidence = list(retrieval_report.get("results") or [])
    entities = extract_question_entities(question)
    single_coverage, aggregate_coverage, uncovered = _entity_stats(entities, evidence)
    agreement = _retrieval_agreement(evidence, config.agreement_top_n)
    top1 = evidence[0].get("rerank_score") if evidence else None
    topk_scores = [
        float(item["rerank_score"]) for item in evidence[:config.routing_top_k]
        if isinstance(item.get("rerank_score"), (int, float))
    ]
    topk_median = statistics.median(topk_scores) if topk_scores else None
    top1_top2_margin = (
        topk_scores[0] - topk_scores[1] if len(topk_scores) >= 2 else None
    )
    low_topk = bool(
        config.calibrated and config.topk_median_threshold is not None
        and topk_median is not None and topk_median < config.topk_median_threshold
    )
    disagreement = bool(
        agreement["top1_mismatch"] and agreement["overlap"] < config.bm25_dense_overlap_threshold
    )
    cross_scope_requested = bool(_CROSS_SCOPE.search(question))
    contexts = {str(item.get("context_id") or "") for item in evidence if item.get("context_id")}
    sections = {tuple(item.get("section_path") or []) for item in evidence}
    has_table = any("table" in " ".join(item.get("section_path") or []).casefold() for item in evidence)
    cross_scope_unmet = bool(
        cross_scope_requested and len(contexts) < 2 and len(sections) < 2 and not has_table
    )
    unresolved = _unresolved_relations(question, entities, evidence)
    citation_gap = bool(
        not generated.get("grounding_valid")
        or (generated.get("answerability") == "supported" and not generated.get("citation_ids"))
    )
    structured = generated.get("structured_response") or {}
    model_unbound_facts = bool(
        generated.get("answerability") == "insufficient"
        and (structured.get("missing_information") or generated.get("missing_information"))
    )
    signals = {
        "calibrated_topk_median_below_threshold": low_topk,
        "bm25_dense_disagreement": disagreement,
        "no_single_chunk_covers_all_entities": bool(entities and single_coverage < config.minimum_entity_coverage),
        "cross_document_section_or_table_needed": cross_scope_unmet,
        "answer_facts_not_fully_cited": citation_gap,
        "llm_reports_unbound_facts": model_unbound_facts,
        "two_or_more_unresolved_entity_relations": unresolved >= config.unresolved_relation_threshold,
    }
    model_reports_gap = generated.get("answerability") in {"insufficient", "conflicting", "invalid"}
    structural_gap = any(
        enabled for name, enabled in signals.items()
        if name not in {"llm_reports_unbound_facts", "calibrated_topk_median_below_threshold"}
    ) or aggregate_coverage < config.minimum_entity_coverage
    # A low calibrated top-k median can escalate an answer that also reports
    # missing evidence, but a score threshold never overrides a grounded,
    # structurally complete single-hop answer by itself.
    objective_gap = structural_gap or (low_topk and model_reports_gap)
    single_hop_insufficient = bool(objective_gap or model_reports_gap)
    reasons = [name for name, enabled in signals.items() if enabled]
    if model_reports_gap:
        reasons.append("single_hop_answer_not_supported")
    # The LLM verdict is only one signal. Escalation also requires a measurable
    # retrieval/citation gap, except for a structurally invalid generated answer.
    escalate = bool(
        single_hop_insufficient
        and (objective_gap or generated.get("answerability") == "invalid")
        and reasons
    )
    return {
        "single_hop_insufficient": single_hop_insufficient,
        "escalate": escalate,
        "reasons": reasons,
        "signals": signals,
        "features": {
            "top1_rerank_score": top1,
            "routing_top_k": config.routing_top_k,
            "topk_rerank_scores": topk_scores,
            "topk_rerank_median": topk_median,
            "top1_top2_margin": top1_top2_margin,
            "bm25_dense_top_overlap": agreement["overlap"],
            "bm25_top_chunk": agreement["bm25_top_chunk"],
            "dense_top_chunk": agreement["dense_top_chunk"],
            "entities": entities,
            "single_chunk_entity_coverage": round(single_coverage, 6),
            "aggregate_entity_coverage": round(aggregate_coverage, 6),
            "uncovered_entities": uncovered,
            "unresolved_relation_count": unresolved,
        },
        "config": asdict(config),
        "truth_source": "deterministic_features_plus_human_calibrated_thresholds_not_llm_self_judgment",
    }


def plan_followup_queries(question: str, analysis: Mapping[str, Any], maximum: int = 2) -> list[str]:
    features = analysis.get("features") or {}
    entities = list(features.get("entities") or [])
    uncovered = list(features.get("uncovered_entities") or [])
    queries: list[str] = []
    focus = uncovered or entities
    if focus:
        queries.append(f"{question} {' '.join(focus[:4])}")
    if len(entities) >= 2:
        queries.append(f"{entities[0]} {entities[1]} 关系 比较 条件 证据")
    if analysis.get("signals", {}).get("cross_document_section_or_table_needed"):
        queries.append(f"{question} 正文 SI 表格 方法 结果")
    if analysis.get("signals", {}).get("bm25_dense_disagreement"):
        queries.append(" ".join(entities[:4]) or question)
    deduplicated: list[str] = []
    for query in queries:
        clean = query.strip()
        if clean and clean != question and clean not in deduplicated:
            deduplicated.append(clean)
    return deduplicated[:maximum]


def _hop_evidence(items: Sequence[Mapping[str, Any]], id_map: Mapping[str, str]) -> list[dict[str, Any]]:
    return [{
        "evidence_id": id_map.get(str(item.get("chunk_id"))),
        "chunk_id": item.get("chunk_id"), "doi": item.get("doi"),
        "context_id": item.get("context_id"), "document_role": item.get("document_role"),
        "section_path": item.get("section_path"), "bm25_score": item.get("bm25_score"),
        "dense_score": item.get("dense_score"), "rrf_score": item.get("rrf_score"),
        "rerank_score": item.get("rerank_score"),
    } for item in items]


def run_adaptive_multihop(
    question: str,
    initial_report: Mapping[str, Any],
    initial_answer: Mapping[str, Any],
    retrieve_fn: Callable[[str, int], Mapping[str, Any]],
    generate_fn: Callable[[str, Sequence[Mapping[str, Any]]], Mapping[str, Any]],
    config: MultiHopConfig = DEFAULT_CONFIG,
) -> dict[str, Any]:
    accumulated = list(initial_report.get("results") or [])
    seen = {str(item.get("chunk_id")) for item in accumulated}
    current_answer = dict(initial_answer)
    analysis = analyze_single_hop(question, initial_report, current_answer, config)
    hops: list[dict[str, Any]] = [{
        "hop": 1, "query": question, "new_chunk_ids": [item.get("chunk_id") for item in accumulated],
        "answerability": current_answer.get("answerability"),
        "grounding_valid": current_answer.get("grounding_valid"),
        "citation_ids": list(current_answer.get("citation_ids") or []),
        "retrieval_latency_ms": initial_report.get("latency_ms"),
        "generation_latency_ms": current_answer.get("latency_ms"),
        "usage": current_answer.get("usage") or {},
        "estimated_cost_usd": current_answer.get("estimated_cost_usd"),
    }]
    if analysis["escalate"]:
        queries = plan_followup_queries(question, analysis, max(0, config.max_hops - 1))
        for hop_number, query in enumerate(queries, start=2):
            report = retrieve_fn(query, config.per_hop_top_k)
            new_items = []
            for item in report.get("results") or []:
                chunk_id = str(item.get("chunk_id"))
                if chunk_id in seen or len(accumulated) >= config.max_final_evidence:
                    continue
                seen.add(chunk_id)
                accumulated.append(item)
                new_items.append(item)
            if new_items:
                current_answer = dict(generate_fn(question, accumulated))
            hops.append({
                "hop": hop_number, "query": query,
                "new_chunk_ids": [item.get("chunk_id") for item in new_items],
                "answerability": current_answer.get("answerability"),
                "grounding_valid": current_answer.get("grounding_valid"),
                "citation_ids": list(current_answer.get("citation_ids") or []),
                "retrieval_latency_ms": report.get("latency_ms"),
                "generation_latency_ms": current_answer.get("latency_ms"),
                "usage": current_answer.get("usage") or {},
                "estimated_cost_usd": current_answer.get("estimated_cost_usd"),
            })
            _, aggregate_coverage, _ = _entity_stats(analysis["features"]["entities"], accumulated)
            if (
                current_answer.get("answerability") == "supported"
                and current_answer.get("grounding_valid")
                and current_answer.get("citation_ids")
                and aggregate_coverage >= config.minimum_entity_coverage
            ):
                break
    id_map = {str(item.get("chunk_id")): f"E{index}" for index, item in enumerate(accumulated, 1)}
    first_ids = set(hops[0]["new_chunk_ids"])
    hops[0]["evidence"] = _hop_evidence(
        [item for item in accumulated if item.get("chunk_id") in first_ids], id_map,
    )
    for hop in hops[1:]:
        chunk_ids = set(hop["new_chunk_ids"])
        hop["evidence"] = _hop_evidence(
            [item for item in accumulated if item.get("chunk_id") in chunk_ids], id_map,
        )
    return {
        "route": "multi_hop" if len(hops) > 1 else "single_hop",
        "hop_count": len(hops), "routing_analysis": analysis,
        "hops": hops, "evidence": accumulated, "answer": current_answer,
        "shared_chunk_store": True,
    }
