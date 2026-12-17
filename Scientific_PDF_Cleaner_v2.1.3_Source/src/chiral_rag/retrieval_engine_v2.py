from __future__ import annotations

import json
import time
import uuid
from dataclasses import asdict, dataclass
from typing import Any, Mapping, Sequence

import numpy as np

from .retrieval_store import load_embedding_matrix, utc_now
from .text import search_tokens


RETRIEVAL_MODES = ("bm25", "dense", "hybrid_rrf", "hybrid_rrf_rerank")


@dataclass
class RetrievalHit:
    chunk_id: str
    document_id: str
    title: str
    doi: str
    context_id: str
    document_role: str
    context_title: str
    ordinal: int
    section_path: list[str]
    page_start: int | None
    page_end: int | None
    token_count: int
    text_clean: str
    previous_chunk_id: str | None
    next_chunk_id: str | None
    related_document_ids: list[str]
    main_document_id: str | None
    bm25_rank: int | None = None
    bm25_score: float | None = None
    dense_rank: int | None = None
    dense_score: float | None = None
    rrf_rank: int | None = None
    rrf_score: float | None = None
    rerank_rank: int | None = None
    rerank_score: float | None = None

    def to_dict(self) -> dict:
        return asdict(self)


def _fts_query(query: str) -> str:
    tokens = []
    for token in search_tokens(query):
        clean = token.replace('"', '""').strip()
        if clean and clean not in tokens:
            tokens.append(clean)
    if not tokens:
        return '"' + query.replace('"', '""') + '"'
    return " OR ".join(f'"{token}"' for token in tokens[:64])


def bm25_search(connection, query: str, limit: int = 100) -> list[tuple[str, float]]:
    expression = _fts_query(query)
    rows = connection.execute(
        """SELECT chunk_id, bm25(chunks_fts, 0.0, 3.0, 2.0, 1.0) AS score
        FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY score LIMIT ?""",
        (expression, limit),
    ).fetchall()
    return [(row["chunk_id"], -float(row["score"])) for row in rows]


def dense_search(
    connection, query: str, embedder, model_id: str, model_revision: str = "", limit: int = 100,
    *, embedding_matrix=None,
) -> list[tuple[str, float]]:
    chunk_ids, matrix = embedding_matrix if embedding_matrix is not None else load_embedding_matrix(connection, model_id, model_revision)
    if not chunk_ids:
        raise RuntimeError(
            f"No embeddings found for {model_id!r}. Run build-index with the same model first."
        )
    query_vector = np.asarray(embedder.encode_query(query), dtype=np.float32).reshape(-1)
    if matrix.shape[1] != query_vector.shape[0]:
        raise ValueError(
            f"Query vector dimension {query_vector.shape[0]} does not match stored dimension {matrix.shape[1]}"
        )
    norm = float(np.linalg.norm(query_vector))
    if norm:
        query_vector /= norm
    scores = matrix @ query_vector
    take = min(max(0, limit), len(chunk_ids))
    if not take:
        return []
    indices = np.argpartition(-scores, take - 1)[:take]
    indices = indices[np.argsort(-scores[indices], kind="stable")]
    return [(chunk_ids[int(index)], float(scores[int(index)])) for index in indices]


def reciprocal_rank_fusion(
    bm25: list[tuple[str, float]], dense: list[tuple[str, float]], rrf_k: int = 60,
) -> list[tuple[str, float]]:
    if rrf_k < 1:
        raise ValueError("rrf_k must be positive")
    fused: dict[str, float] = {}
    for ranking in (bm25, dense):
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def reciprocal_rank_fusion_many(
    rankings: Sequence[Sequence[tuple[str, float]]], rrf_k: int = 60,
) -> list[tuple[str, float]]:
    if rrf_k < 1:
        raise ValueError("rrf_k must be positive")
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, (chunk_id, _) in enumerate(ranking, start=1):
            fused[chunk_id] = fused.get(chunk_id, 0.0) + 1.0 / (rrf_k + rank)
    return sorted(fused.items(), key=lambda item: (-item[1], item[0]))


def _query_specs(query: str, variants: Sequence[Mapping[str, Any] | str] | None) -> list[dict[str, str]]:
    specs = [{"query": query, "lane": "direct", "purpose": "original user intent", "transfer_basis": ""}]
    seen = {query.casefold().strip()}
    for raw in variants or []:
        if isinstance(raw, Mapping):
            value = str(raw.get("query") or "").strip()
            lane = str(raw.get("lane") or "direct").strip()
            purpose = str(raw.get("purpose") or "").strip()
            transfer_basis = str(raw.get("transfer_basis") or "").strip()
        else:
            value, lane, purpose, transfer_basis = str(raw).strip(), "direct", "query rewrite", ""
        key = value.casefold()
        if not value or key in seen:
            continue
        seen.add(key)
        if lane not in {"direct", "conceptual_bridge", "analogical"}:
            lane = "direct"
        specs.append({"query": value, "lane": lane, "purpose": purpose, "transfer_basis": transfer_basis})
    return specs[:7]


def _lane_provenance(
    specs: Sequence[Mapping[str, str]],
    sparse_rankings: Sequence[Sequence[tuple[str, float]]],
    dense_rankings: Sequence[Sequence[tuple[str, float]]],
    *, limit_per_query: int = 40,
) -> dict[str, list[dict[str, Any]]]:
    provenance: dict[str, list[dict[str, Any]]] = {}
    for spec, sparse, dense in zip(specs, sparse_rankings, dense_rankings):
        ranks: dict[str, dict[str, int]] = {}
        for rank, (chunk_id, _) in enumerate(sparse[:limit_per_query], 1):
            ranks.setdefault(chunk_id, {})["bm25_rank"] = rank
        for rank, (chunk_id, _) in enumerate(dense[:limit_per_query], 1):
            ranks.setdefault(chunk_id, {})["dense_rank"] = rank
        for chunk_id, rank_info in ranks.items():
            provenance.setdefault(chunk_id, []).append({**dict(spec), **rank_info})
    return provenance


def _dominant_lane(sources: Sequence[Mapping[str, Any]]) -> str:
    priority = {"direct": 0, "conceptual_bridge": 1, "analogical": 2}
    if not sources:
        return "unclassified"
    best = min(sources, key=lambda source: (
        min(int(source.get("bm25_rank") or 10**9), int(source.get("dense_rank") or 10**9)),
        priority.get(str(source.get("lane") or ""), 9),
    ))
    return str(best.get("lane") or "unclassified")


def _evidence_role(sources: Sequence[Mapping[str, Any]]) -> str:
    lane = _dominant_lane(sources)
    return {
        "direct": "direct_candidate",
        "conceptual_bridge": "conceptual_bridge_candidate",
        "analogical": "analogical_candidate",
    }.get(lane, "unclassified_candidate")


def _lane_diverse_hits(
    hits: Sequence[RetrievalHit], top_k: int,
    provenance: Mapping[str, Sequence[Mapping[str, Any]]],
) -> list[RetrievalHit]:
    if top_k <= 0:
        return []
    selected: list[RetrievalHit] = []
    selected_ids: set[str] = set()
    requested_lanes = {
        str(source.get("lane")) for sources in provenance.values() for source in sources
    }
    quota = 2 if top_k >= 8 else 1
    for lane in ("conceptual_bridge", "analogical"):
        if lane not in requested_lanes:
            continue
        candidates = [
            hit for hit in hits
            if _dominant_lane(provenance.get(hit.chunk_id, [])) == lane
            and hit.chunk_id not in selected_ids
        ]
        candidates.sort(key=lambda hit: hit.rerank_rank or 10**9)
        for hit in candidates[:quota]:
            selected.append(hit)
            selected_ids.add(hit.chunk_id)
    for hit in hits:
        if len(selected) >= top_k:
            break
        if hit.chunk_id not in selected_ids:
            selected.append(hit)
            selected_ids.add(hit.chunk_id)
    rank_order = {hit.chunk_id: index for index, hit in enumerate(hits)}
    selected.sort(key=lambda hit: rank_order[hit.chunk_id])
    return selected[:top_k]


def _normalize_doi(value: str) -> str:
    doi = str(value or "").strip().casefold()
    for prefix in ("https://doi.org/", "http://doi.org/", "doi:"):
        if doi.startswith(prefix):
            doi = doi[len(prefix):].strip()
    return doi.rstrip("./")


def _restrict_ranking_to_doi(connection, ranking: list[tuple[str, float]], doi: str) -> list[tuple[str, float]]:
    normalized = _normalize_doi(doi)
    if not normalized or not ranking:
        return ranking
    ids = [chunk_id for chunk_id, _ in ranking]
    placeholders = ",".join("?" for _ in ids)
    rows = connection.execute(
        f"""SELECT c.chunk_id, d.doi FROM chunks c
        JOIN documents d ON d.document_id = c.document_id
        WHERE c.chunk_id IN ({placeholders})""", ids,
    ).fetchall()
    allowed = {
        str(row["chunk_id"]) for row in rows
        if _normalize_doi(str(row["doi"] or "")) == normalized
    }
    return [item for item in ranking if item[0] in allowed]


def _load_hit_rows(connection, chunk_ids: list[str]) -> dict[str, Any]:
    if not chunk_ids:
        return {}
    placeholders = ",".join("?" for _ in chunk_ids)
    rows = connection.execute(
        f"""SELECT c.*, d.title, d.doi, d.context_id, d.document_role, d.context_title
        FROM chunks c JOIN documents d ON d.document_id = c.document_id
        WHERE c.chunk_id IN ({placeholders})""",
        chunk_ids,
    ).fetchall()
    return {row["chunk_id"]: row for row in rows}


def _make_hits(
    connection,
    ordered_ids: list[str],
    bm25: list[tuple[str, float]],
    dense: list[tuple[str, float]],
    fused: list[tuple[str, float]],
) -> list[RetrievalHit]:
    rows = _load_hit_rows(connection, ordered_ids)
    context_ids = sorted({str(row["context_id"]) for row in rows.values()})
    related: dict[str, list[tuple[str, str]]] = {}
    if context_ids:
        placeholders = ",".join("?" for _ in context_ids)
        for row in connection.execute(
            f"""SELECT context_id, document_id, document_role FROM documents
            WHERE context_id IN ({placeholders}) ORDER BY document_role, document_id""",
            context_ids,
        ):
            related.setdefault(str(row["context_id"]), []).append(
                (str(row["document_id"]), str(row["document_role"]))
            )
    bm25_map = {chunk_id: (rank, score) for rank, (chunk_id, score) in enumerate(bm25, 1)}
    dense_map = {chunk_id: (rank, score) for rank, (chunk_id, score) in enumerate(dense, 1)}
    rrf_map = {chunk_id: (rank, score) for rank, (chunk_id, score) in enumerate(fused, 1)}
    hits: list[RetrievalHit] = []
    for chunk_id in ordered_ids:
        row = rows[chunk_id]
        bm25_value = bm25_map.get(chunk_id)
        dense_value = dense_map.get(chunk_id)
        rrf_value = rrf_map.get(chunk_id)
        siblings = related.get(str(row["context_id"]), [])
        hits.append(RetrievalHit(
            chunk_id=chunk_id, document_id=row["document_id"], title=row["title"],
            doi=row["doi"] or "", context_id=row["context_id"],
            document_role=row["document_role"], context_title=row["context_title"],
            ordinal=int(row["ordinal"]), section_path=json.loads(row["section_path_json"]),
            page_start=row["page_start"], page_end=row["page_end"],
            token_count=int(row["token_count"]), text_clean=row["text_clean"],
            previous_chunk_id=row["previous_chunk_id"], next_chunk_id=row["next_chunk_id"],
            related_document_ids=[document_id for document_id, _ in siblings],
            main_document_id=next(
                (document_id for document_id, role in siblings if role == "main"), None,
            ),
            bm25_rank=bm25_value[0] if bm25_value else None,
            bm25_score=bm25_value[1] if bm25_value else None,
            dense_rank=dense_value[0] if dense_value else None,
            dense_score=dense_value[1] if dense_value else None,
            rrf_rank=rrf_value[0] if rrf_value else None,
            rrf_score=rrf_value[1] if rrf_value else None,
        ))
    return hits


def retrieve(
    connection,
    query: str,
    mode: str,
    embedder=None,
    reranker=None,
    model_id: str = "hashing-v1",
    model_revision: str = "",
    bm25_candidates: int = 100,
    dense_candidates: int = 100,
    rrf_candidates: int = 50,
    top_k: int = 8,
    rrf_k: int = 60,
    rerank_batch_size: int = 1,
    log_query: bool = True,
    doi_filter: str = "",
    query_variants: Sequence[Mapping[str, Any] | str] | None = None,
    embedding_matrix_snapshot=None,
) -> dict:
    if mode not in RETRIEVAL_MODES:
        raise ValueError(f"Unknown mode {mode!r}; choose from {', '.join(RETRIEVAL_MODES)}")
    query = query.strip()
    if not query:
        raise ValueError("Query cannot be empty")
    total_started = time.perf_counter()
    specs = _query_specs(query, query_variants)
    bm25_started = time.perf_counter()
    sparse_rankings = [
        bm25_search(connection, spec["query"], bm25_candidates) if mode != "dense" else []
        for spec in specs
    ]
    bm25 = (
        sparse_rankings[0] if len(sparse_rankings) == 1
        else reciprocal_rank_fusion_many(sparse_rankings, rrf_k)
    )
    bm25_ms = (time.perf_counter() - bm25_started) * 1000

    dense_started = time.perf_counter()
    if mode != "bm25":
        if embedder is None:
            raise ValueError("Dense and hybrid modes require an embedder")
        # Callers evaluating an immutable database may pass one frozen matrix
        # snapshot across queries. Ordinary application calls still load a fresh
        # snapshot per retrieval so newly ingested chunks cannot go stale.
        embedding_matrix = (
            embedding_matrix_snapshot if embedding_matrix_snapshot is not None
            else load_embedding_matrix(connection, model_id, model_revision)
        )
        dense_rankings = [
            dense_search(connection, spec["query"], embedder, model_id, model_revision, dense_candidates,
                         embedding_matrix=embedding_matrix)
            for spec in specs
        ]
        dense = (
            dense_rankings[0] if len(dense_rankings) == 1
            else reciprocal_rank_fusion_many(dense_rankings, rrf_k)
        )
    else:
        dense_rankings = [[] for _ in specs]
        dense = []
    dense_ms = (time.perf_counter() - dense_started) * 1000

    if doi_filter:
        bm25 = _restrict_ranking_to_doi(connection, bm25, doi_filter)
        dense = _restrict_ranking_to_doi(connection, dense, doi_filter)

    if mode == "bm25":
        fused = []
        ordered_ids = [chunk_id for chunk_id, _ in bm25[:top_k]]
    elif mode == "dense":
        fused = []
        ordered_ids = [chunk_id for chunk_id, _ in dense[:top_k]]
    else:
        fused = reciprocal_rank_fusion(bm25, dense, rrf_k)
        ordered_ids = [chunk_id for chunk_id, _ in fused[:rrf_candidates]]
    # Keep the full candidate universe for audit.  Ranking and selection are
    # deterministic and these records are returned to the local UI unchanged.
    all_candidate_ids = (
        [chunk_id for chunk_id, _ in bm25] if mode == "bm25" else
        [chunk_id for chunk_id, _ in dense] if mode == "dense" else
        [chunk_id for chunk_id, _ in fused]
    )
    all_candidate_hits = _make_hits(connection, all_candidate_ids, bm25, dense, fused)
    provenance = _lane_provenance(
        specs, sparse_rankings, dense_rankings,
        limit_per_query=max(bm25_candidates, dense_candidates),
    )
    hit_by_id = {hit.chunk_id: hit for hit in all_candidate_hits}
    hits = [hit_by_id[chunk_id] for chunk_id in ordered_ids]

    rerank_started = time.perf_counter()
    if mode == "hybrid_rrf_rerank":
        if reranker is None:
            raise ValueError("hybrid_rrf_rerank mode requires a reranker")
        documents = [
            f"Context title: {hit.context_title}\nDOI: {hit.doi or 'unknown'}\n"
            f"Source role: {hit.document_role}\nDocument title: {hit.title}\n"
            f"Section: {' > '.join(hit.section_path) or 'Unsectioned'}\n"
            f"Passage: {hit.text_clean}" for hit in hits
        ]
        rerank_query = query
        if len(specs) > 1:
            rerank_query += "\nSemantic retrieval intentions:\n" + "\n".join(
                f"[{spec['lane']}] {spec['query']}" for spec in specs[1:]
            )
        scores = reranker.score(rerank_query, documents, batch_size=rerank_batch_size)
        for hit, score in zip(hits, scores):
            hit.rerank_score = float(score)
        hits.sort(key=lambda item: (
            -(item.rerank_score if item.rerank_score is not None else float("-inf")),
            item.chunk_id,
        ))
        for rank, hit in enumerate(hits, start=1):
            hit.rerank_rank = rank
    rerank_ms = (time.perf_counter() - rerank_started) * 1000
    final_hits = _lane_diverse_hits(hits, top_k, provenance) if len(specs) > 1 else hits[:top_k]
    final_ids = {hit.chunk_id for hit in final_hits}
    reranked_ids = {hit.chunk_id for hit in hits} if mode == "hybrid_rrf_rerank" else set()
    candidate_audit = []
    for hit in all_candidate_hits:
        item = hit.to_dict()
        item["query_provenance"] = list(provenance.get(hit.chunk_id, []))
        item["retrieval_lanes"] = list(dict.fromkeys(
            str(source.get("lane")) for source in provenance.get(hit.chunk_id, []) if source.get("lane")
        ))
        item["evidence_role"] = _evidence_role(provenance.get(hit.chunk_id, []))
        if hit.chunk_id in final_ids:
            status = "selected_final_evidence"
            status_label = "已选为最终证据"
            reason = f"最终 Top-{top_k}；综合重排并保留 direct/bridge/analogical 检索通道覆盖"
        elif hit.chunk_id in reranked_ids:
            status = "reranked_not_selected"
            status_label = "已重排但未进入最终证据"
            reason = f"进入 Cross-Encoder Top-{rrf_candidates} 重排，但最终排名低于 Top-{top_k}"
        elif mode.startswith("hybrid"):
            status = "not_reranked"
            status_label = "未进入重排池"
            reason = f"RRF 排名低于进入重排池的 Top-{rrf_candidates}"
        else:
            status = "not_selected"
            status_label = "召回但未进入最终证据"
            reason = f"{mode} 排名低于最终 Top-{top_k}"
        item["selection_status"] = status
        item["selection_label"] = status_label
        item["selection_reason"] = reason
        candidate_audit.append(item)
    total_ms = (time.perf_counter() - total_started) * 1000
    parameters = {
        "model_id": model_id, "model_revision": model_revision,
        "bm25_candidates": bm25_candidates, "dense_candidates": dense_candidates,
        "rrf_candidates": rrf_candidates, "top_k": top_k, "rrf_k": rrf_k,
        "doi_filter": _normalize_doi(doi_filter) or None,
        "query_variants": specs[1:],
    }
    output = {
        "query": query, "mode": mode, "parameters": parameters,
        "latency_ms": {
            "bm25": round(bm25_ms, 3), "dense": round(dense_ms, 3),
            "rerank": round(rerank_ms, 3), "total": round(total_ms, 3),
        },
        "candidate_counts": {
            "bm25": len(bm25), "dense": len(dense),
            "union": len(set(item[0] for item in bm25) | set(item[0] for item in dense)),
            "reranked": len(ordered_ids) if mode == "hybrid_rrf_rerank" else 0,
        },
        # A deterministic, user-facing explanation of retrieval mechanics.
        # It contains no model chain-of-thought and introduces no extra call.
        "retrieval_trace": {
            "query_terms": search_tokens(query)[:64],
            "query_lanes": specs,
            "pipeline": (
                ["BM25 关键词召回"] if mode != "dense" else []
            ) + (
                ["BGE 语义向量召回"] if mode != "bm25" else []
            ) + (["RRF 名次融合（k=60)"] if mode.startswith("hybrid") else []) + (
                ["Cross-Encoder 重排"] if mode == "hybrid_rrf_rerank" else []
            ),
            "candidate_counts": {
                "bm25": len(bm25), "dense": len(dense),
                "merged": len(fused) if fused else max(len(bm25), len(dense)),
                "reranked": len(ordered_ids) if mode == "hybrid_rrf_rerank" else 0,
                "final": len(final_hits),
            },
            "fts_expression": _fts_query(query) if mode != "dense" else None,
            "dense_query": query if mode != "bm25" else None,
            "reranker_input_template": (
                "Context title + DOI + source role + document title + section + passage"
                if mode == "hybrid_rrf_rerank" else None
            ),
            "candidate_audit": candidate_audit,
            "content_source": "本机 SQLite 切块缓存（不重新解析 PDF）",
            "scope": {"doi": _normalize_doi(doi_filter) or None},
            "note": "该轨迹由本次已有检索数据生成；没有额外 LLM 调用，也不展示模型私有逐词思维链。",
        },
        "results": [],
    }
    for hit in final_hits:
        item = hit.to_dict()
        item["query_provenance"] = list(provenance.get(hit.chunk_id, []))
        item["retrieval_lanes"] = list(dict.fromkeys(
            str(source.get("lane")) for source in provenance.get(hit.chunk_id, []) if source.get("lane")
        ))
        item["evidence_role"] = _evidence_role(provenance.get(hit.chunk_id, []))
        output["results"].append(item)
    if log_query:
        query_id = str(uuid.uuid4())
        with connection:
            connection.execute(
                "INSERT INTO query_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    query_id, query, mode, json.dumps(parameters, ensure_ascii=False),
                    json.dumps(output["results"], ensure_ascii=False), bm25_ms, dense_ms,
                    rerank_ms, total_ms, utc_now(),
                ),
            )
        output["query_id"] = query_id
    return output
