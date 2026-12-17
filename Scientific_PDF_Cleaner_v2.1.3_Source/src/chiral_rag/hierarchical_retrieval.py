"""Paper-first retrieval with a full-corpus passage fallback.

The paper lane is a positive routing signal.  In ``soft`` mode, a low or
missing abstract never excludes a passage returned by the full-corpus lane.
``hard`` mode exists only as an explicit experimental control.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
import math
from pathlib import Path
import time
from typing import Any, Mapping, Sequence
import uuid

import numpy as np

from .retrieval_engine_v2 import (
    _evidence_role, _lane_diverse_hits, _lane_provenance, _make_hits, _query_specs, bm25_search, dense_search,
    reciprocal_rank_fusion, reciprocal_rank_fusion_many,
)
from .retrieval_store import load_embedding_matrix, utc_now
from .text import search_tokens


HIERARCHICAL_MODES = ("flat", "hard_abstract_gate", "soft_abstract_fallback")


@dataclass(frozen=True)
class PaperProfile:
    context_id: str
    title: str
    doi: str
    abstract: str
    abstract_status: str
    document_ids: tuple[str, ...]
    source_roles: tuple[str, ...]

    @property
    def retrieval_text(self) -> str:
        abstract = self.abstract.strip()
        return f"Title: {self.title}\nAbstract: {abstract}" if abstract else f"Title: {self.title}"


def _read_abstract(stage1_folder: str) -> tuple[str, str]:
    path = Path(stage1_folder) / "03_abstract_signatures.json"
    if not path.exists():
        return "", "missing"
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, TypeError):
        return "", "damaged"
    abstract = str(payload.get("abstract") or "").strip()
    return (abstract, "available") if abstract else ("", "missing")


def load_paper_profiles(connection) -> list[PaperProfile]:
    """Group MAIN and SI under one paper identity and prefer the MAIN abstract."""
    rows = [dict(row) for row in connection.execute(
        """SELECT document_id,title,doi,context_id,document_role,context_title,stage1_folder
        FROM documents ORDER BY context_id,
        CASE document_role WHEN 'main' THEN 0 ELSE 1 END, document_id"""
    )]
    groups: dict[str, list[dict]] = {}
    for row in rows:
        key = str(row.get("context_id") or f"document:{row['document_id']}")
        groups.setdefault(key, []).append(row)
    profiles = []
    for context_id, documents in groups.items():
        title = str(documents[0].get("context_title") or documents[0].get("title") or context_id)
        doi = next((str(row.get("doi") or "") for row in documents if row.get("doi")), "")
        abstract = ""
        statuses = []
        # MAIN is first.  SI guidance is only a fallback and stays auditable.
        for row in documents:
            value, status = _read_abstract(str(row.get("stage1_folder") or ""))
            statuses.append(status)
            if value:
                abstract = value
                break
        status = "available" if abstract else ("damaged" if "damaged" in statuses else "missing")
        profiles.append(PaperProfile(
            context_id=context_id, title=title, doi=doi, abstract=abstract,
            abstract_status=status,
            document_ids=tuple(str(row["document_id"]) for row in documents),
            source_roles=tuple(sorted({str(row.get("document_role") or "main") for row in documents})),
        ))
    return profiles


def _bm25_rank(texts: Sequence[str], query: str) -> list[tuple[int, float]]:
    tokens_by_doc = [search_tokens(text) for text in texts]
    query_terms = list(dict.fromkeys(search_tokens(query)))
    if not query_terms or not texts:
        return []
    lengths = [len(tokens) for tokens in tokens_by_doc]
    average = max(1.0, sum(lengths) / len(lengths))
    document_frequency = {
        term: sum(term in set(tokens) for tokens in tokens_by_doc) for term in query_terms
    }
    scored = []
    for index, tokens in enumerate(tokens_by_doc):
        counts: dict[str, int] = {}
        for token in tokens:
            counts[token] = counts.get(token, 0) + 1
        score = 0.0
        for term in query_terms:
            tf = counts.get(term, 0)
            if not tf:
                continue
            df = document_frequency[term]
            idf = math.log(1.0 + (len(texts) - df + 0.5) / (df + 0.5))
            score += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * lengths[index] / average))
        if score:
            scored.append((index, score))
    return sorted(scored, key=lambda item: (-item[1], item[0]))


class PaperIndex:
    def __init__(self, profiles: Sequence[PaperProfile], embedder, *, batch_size: int = 8) -> None:
        self.profiles = list(profiles)
        self.texts = [profile.retrieval_text for profile in self.profiles]
        self.vectors = np.asarray(
            embedder.encode_documents(self.texts, batch_size=batch_size), dtype=np.float32,
        ) if self.texts else np.empty((0, 0), dtype=np.float32)

    def search(
        self, query: str, *, query_variants: Sequence[Mapping[str, Any] | str] | None = None,
        rrf_k: int = 60,
    ) -> tuple[list[tuple[str, float]], dict[str, dict[str, int]]]:
        specs = _query_specs(query, query_variants)
        sparse_rankings = []
        dense_rankings = []
        provenance: dict[str, dict[str, int]] = {}
        for spec in specs:
            sparse = [(self.profiles[i].context_id, score) for i, score in _bm25_rank(self.texts, spec["query"])]
            query_vector = np.asarray(self._embed_query(spec["query"]), dtype=np.float32)
            dense = []
            if len(self.vectors):
                scores = self.vectors @ query_vector
                order = np.argsort(-scores, kind="stable")
                dense = [(self.profiles[int(i)].context_id, float(scores[int(i)])) for i in order]
            sparse_rankings.append(sparse)
            dense_rankings.append(dense)
        sparse = reciprocal_rank_fusion_many(sparse_rankings, rrf_k) if len(specs) > 1 else sparse_rankings[0]
        dense = reciprocal_rank_fusion_many(dense_rankings, rrf_k) if len(specs) > 1 else dense_rankings[0]
        for rank, (context_id, _) in enumerate(sparse, 1):
            provenance.setdefault(context_id, {})["paper_bm25_rank"] = rank
        for rank, (context_id, _) in enumerate(dense, 1):
            provenance.setdefault(context_id, {})["paper_dense_rank"] = rank
        return reciprocal_rank_fusion(sparse, dense, rrf_k), provenance

    def bind_query_embedder(self, embedder) -> None:
        self._query_embedder = embedder

    def _embed_query(self, query: str) -> np.ndarray:
        if not hasattr(self, "_query_embedder"):
            raise RuntimeError("PaperIndex.bind_query_embedder must be called before search")
        return self._query_embedder.encode_query(query)


def _best_guided_chunks(
    paper_ranking: Sequence[tuple[str, float]], chunk_ids: Sequence[str], matrix: np.ndarray,
    query_vector: np.ndarray, context_by_chunk: Mapping[str, str], *,
    paper_limit: int, chunks_per_paper: int,
) -> list[tuple[str, float]]:
    scores = matrix @ query_vector
    positions: dict[str, list[int]] = {}
    for index, chunk_id in enumerate(chunk_ids):
        positions.setdefault(context_by_chunk.get(chunk_id, ""), []).append(index)
    output = []
    for paper_rank, (context_id, _) in enumerate(paper_ranking[:paper_limit], 1):
        candidates = positions.get(context_id, [])
        candidates.sort(key=lambda index: (-float(scores[index]), chunk_ids[index]))
        for local_rank, index in enumerate(candidates[:chunks_per_paper], 1):
            # The score is diagnostic only; RRF below uses rank, not raw values.
            output.append((chunk_ids[index], 1.0 / (paper_rank * 10 + local_rank)))
    return output


def _select_with_context_cap(hits, top_k: int, max_per_context: int | None):
    if not max_per_context or max_per_context < 1:
        return list(hits[:top_k])
    selected = []
    counts: dict[str, int] = {}
    deferred = []
    for hit in hits:
        key = hit.context_id or hit.document_id
        if counts.get(key, 0) < max_per_context:
            selected.append(hit)
            counts[key] = counts.get(key, 0) + 1
        else:
            deferred.append(hit)
        if len(selected) == top_k:
            return selected
    selected.extend(deferred[:max(0, top_k - len(selected))])
    return selected[:top_k]


def retrieve_hierarchical(
    connection, query: str, *, mode: str, paper_index: PaperIndex,
    embedder, reranker, model_id: str, model_revision: str = "",
    query_variants: Sequence[Mapping[str, Any] | str] | None = None,
    paper_candidates: int = 20, chunks_per_paper: int = 2,
    bm25_candidates: int = 400, dense_candidates: int = 400,
    rrf_candidates: int = 100, top_k: int = 20, rrf_k: int = 60,
    rerank_batch_size: int = 1, max_chunks_per_context: int | None = None,
    embedding_matrix_snapshot=None,
    log_query: bool = False,
) -> dict:
    if mode not in HIERARCHICAL_MODES:
        raise ValueError(f"Unknown hierarchical mode: {mode}")
    query = query.strip()
    if not query:
        raise ValueError("Query cannot be empty")
    started = time.perf_counter()
    specs = _query_specs(query, query_variants)
    sparse_rankings = [bm25_search(connection, spec["query"], bm25_candidates) for spec in specs]
    sparse = reciprocal_rank_fusion_many(sparse_rankings, rrf_k) if len(specs) > 1 else sparse_rankings[0]
    snapshot = embedding_matrix_snapshot or load_embedding_matrix(connection, model_id, model_revision)
    dense_rankings = [
        dense_search(connection, spec["query"], embedder, model_id, model_revision,
                     dense_candidates, embedding_matrix=snapshot)
        for spec in specs
    ]
    dense = reciprocal_rank_fusion_many(dense_rankings, rrf_k) if len(specs) > 1 else dense_rankings[0]
    flat = reciprocal_rank_fusion(sparse, dense, rrf_k)
    all_ids = list(dict.fromkeys([chunk_id for chunk_id, _ in flat]))
    all_hits = _make_hits(connection, all_ids, sparse, dense, flat)
    context_by_chunk = {hit.chunk_id: (hit.context_id or hit.document_id) for hit in all_hits}
    # Map every stored vector, including chunks outside the truncated flat lane.
    matrix_ids, matrix = snapshot
    if set(matrix_ids) - set(context_by_chunk):
        # A production corpus can contain more chunk ids than SQLite's bound
        # parameter limit.  This full mapping is cheap, deterministic, and
        # avoids constructing a several-thousand-placeholder IN clause.
        for row in connection.execute(
            f"""SELECT c.chunk_id,d.context_id,d.document_id FROM chunks c
            JOIN documents d USING(document_id)""",
        ):
            context_by_chunk[row["chunk_id"]] = row["context_id"] or row["document_id"]
    paper_index.bind_query_embedder(embedder)
    paper_ranking, paper_provenance = paper_index.search(
        query, query_variants=query_variants, rrf_k=rrf_k,
    )
    query_vector = np.asarray(embedder.encode_query(query), dtype=np.float32).reshape(-1)
    guided = _best_guided_chunks(
        paper_ranking, matrix_ids, matrix, query_vector, context_by_chunk,
        paper_limit=paper_candidates, chunks_per_paper=chunks_per_paper,
    )
    allowed = {context_id for context_id, _ in paper_ranking[:paper_candidates]}
    if mode == "flat":
        routed = flat
    elif mode == "hard_abstract_gate":
        routed = [item for item in reciprocal_rank_fusion(flat, guided, rrf_k)
                  if context_by_chunk.get(item[0]) in allowed]
    else:
        routed = reciprocal_rank_fusion(flat, guided, rrf_k)
    candidate_ids = [chunk_id for chunk_id, _ in routed[:rrf_candidates]]
    # Guided chunks may originate outside the flat candidate universe.
    missing = [chunk_id for chunk_id in candidate_ids if chunk_id not in {hit.chunk_id for hit in all_hits}]
    if missing:
        extra = _make_hits(connection, missing, sparse, dense, routed)
        all_hits.extend(extra)
    hit_by_id = {hit.chunk_id: hit for hit in all_hits}
    hits = [hit_by_id[chunk_id] for chunk_id in candidate_ids]
    documents = [
        f"Context title: {hit.context_title}\nDOI: {hit.doi or 'unknown'}\n"
        f"Source role: {hit.document_role}\nDocument title: {hit.title}\n"
        f"Section: {' > '.join(hit.section_path) or 'Unsectioned'}\nPassage: {hit.text_clean}"
        for hit in hits
    ]
    rerank_query = query
    if len(specs) > 1:
        rerank_query += "\nSemantic retrieval intentions:\n" + "\n".join(
            f"[{spec['lane']}] {spec['query']}" for spec in specs[1:]
        )
    scores = reranker.score(rerank_query, documents, batch_size=rerank_batch_size) if hits else []
    for hit, score in zip(hits, scores):
        hit.rerank_score = float(score)
    hits.sort(key=lambda hit: (-(hit.rerank_score if hit.rerank_score is not None else -math.inf), hit.chunk_id))
    for rank, hit in enumerate(hits, 1):
        hit.rerank_rank = rank
    provenance = _lane_provenance(
        specs, sparse_rankings, dense_rankings,
        limit_per_query=max(bm25_candidates, dense_candidates),
    )
    lane_balanced = _lane_diverse_hits(hits, min(len(hits), max(top_k, top_k * 2)), provenance) if len(specs) > 1 else hits
    final_hits = _select_with_context_cap(lane_balanced, top_k, max_chunks_per_context)
    final_ids = {hit.chunk_id for hit in final_hits}
    paper_rank_lookup = {context_id: rank for rank, (context_id, _) in enumerate(paper_ranking, 1)}
    flat_ids = {chunk_id for chunk_id, _ in flat}
    guided_ids = {chunk_id for chunk_id, _ in guided}
    def serialize_hit(hit):
        item = hit.to_dict()
        item["paper_rank"] = paper_rank_lookup.get(hit.context_id)
        item["paper_provenance"] = paper_provenance.get(hit.context_id, {})
        item["routing_sources"] = [
            lane for lane, identifiers in (("full_corpus", flat_ids), ("paper_guided", guided_ids))
            if hit.chunk_id in identifiers
        ]
        sources = list(provenance.get(hit.chunk_id, []))
        if not sources and hit.chunk_id in guided_ids:
            sources = [dict(specs[0])]
        item["query_provenance"] = sources
        item["retrieval_lanes"] = list(dict.fromkeys(spec["lane"] for spec in sources))
        item["evidence_role"] = _evidence_role(sources)
        return item

    result_rows = [serialize_hit(hit) for hit in final_hits]
    candidate_audit = []
    for hit in hits:
        item = serialize_hit(hit)
        if hit.chunk_id in final_ids:
            item.update(
                selection_status="selected_final_evidence",
                selection_label="已选为最终证据",
                selection_reason=(
                    f"摘要软引导与全库召回融合后进入 Top-{top_k}；"
                    f"同一论文最多保留 {max_chunks_per_context or top_k} 个切块"
                ),
            )
        else:
            item.update(
                selection_status="reranked_not_selected",
                selection_label="已重排但未进入最终证据",
                selection_reason=f"进入 Cross-Encoder Top-{rrf_candidates} 重排，但未进入最终 Top-{top_k}",
            )
        candidate_audit.append(item)
    profile_by_context = {profile.context_id: profile for profile in paper_index.profiles}
    elapsed = (time.perf_counter() - started) * 1000
    output = {
        "query": query, "mode": mode,
        "parameters": {
            "paper_candidates": paper_candidates, "chunks_per_paper": chunks_per_paper,
            "bm25_candidates": bm25_candidates, "dense_candidates": dense_candidates,
            "rrf_candidates": rrf_candidates, "top_k": top_k, "rrf_k": rrf_k,
            "max_chunks_per_context": max_chunks_per_context,
        },
        "latency_ms": {"total": round(elapsed, 3)},
        "candidate_counts": {
            "paper_profiles": len(paper_index.profiles), "paper_selected": min(paper_candidates, len(paper_ranking)),
            "full_corpus": len(flat), "paper_guided": len(guided), "reranked": len(hits),
            "final": len(final_hits),
        },
        "retrieval_trace": {
            "query_terms": search_tokens(query)[:64],
            "query_lanes": specs,
            "pipeline": [
                "论文标题/摘要 BM25 + BGE 路由", "全库切块 BM25 + BGE 召回",
                "摘要软引导与全库回退 RRF 融合", "Cross-Encoder 重排", "论文来源上限",
            ],
            "candidate_counts": {
                "bm25": len(sparse), "dense": len(dense), "merged": len(routed),
                "reranked": len(hits), "final": len(final_hits),
            },
            "fts_expression": " | ".join(spec["query"] for spec in specs),
            "dense_query": " | ".join(spec["query"] for spec in specs),
            "reranker_input_template": "Context title + DOI + source role + document title + section + passage",
            "paper_ranking": [{
                "rank": rank, "context_id": context_id,
                "title": profile_by_context[context_id].title,
                "doi": profile_by_context[context_id].doi,
                "abstract_status": profile_by_context[context_id].abstract_status,
                "selected_by_hard_gate": context_id in allowed,
                **paper_provenance.get(context_id, {}),
            } for rank, (context_id, _) in enumerate(paper_ranking, 1)],
            "final_context_count": len({hit.context_id or hit.document_id for hit in final_hits}),
            "full_corpus_fallback_enabled": mode != "hard_abstract_gate",
            "candidate_audit": candidate_audit,
            "content_source": "本机 SQLite 切块缓存与 stage1 摘要（不重新解析 PDF）",
            "scope": {"doi": None},
            "note": "Paper scores are fused by rank. Abstract scores never multiply or zero full-corpus passage scores.",
        },
        "results": result_rows,
        "selected_chunk_ids": sorted(final_ids),
    }
    if log_query:
        query_id = str(uuid.uuid4())
        with connection:
            connection.execute(
                "INSERT INTO query_logs VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    query_id, query, mode, json.dumps(output["parameters"], ensure_ascii=False),
                    json.dumps(output["results"], ensure_ascii=False), 0.0, 0.0, 0.0,
                    elapsed, utc_now(),
                ),
            )
        output["query_id"] = query_id
    return output
