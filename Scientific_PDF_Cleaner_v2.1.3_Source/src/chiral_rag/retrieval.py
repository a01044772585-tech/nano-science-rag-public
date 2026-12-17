from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass

import numpy as np

from .database import blob_vector
from .text import hashing_embedding, search_tokens


@dataclass
class SearchResult:
    child_id: str
    parent_id: str
    document_id: str
    title: str
    version: str
    section_path: list[str]
    text: str
    page_start: int | None
    page_end: int | None
    score: float
    dense_rank: int | None = None
    sparse_rank: int | None = None
    has_anaphora: bool = False
    previous_child_id: str | None = None
    next_child_id: str | None = None


def _dense_search(connection: sqlite3.Connection, query: str, version: str, limit: int) -> list[tuple[str, float]]:
    query_vector = hashing_embedding(query)
    scored: list[tuple[str, float]] = []
    for row in connection.execute(
        "SELECT child_id, embedding, embedding_dim FROM children WHERE version = ?", (version,)
    ):
        vector = blob_vector(row["embedding"], row["embedding_dim"])
        scored.append((row["child_id"], float(np.dot(query_vector, vector))))
    return sorted(scored, key=lambda item: item[1], reverse=True)[:limit]


def _fts_query(query: str) -> str:
    tokens = [re.sub(r'[^\w\u4e00-\u9fff.+−-]', '', token) for token in search_tokens(query)]
    tokens = [token for token in tokens if token]
    return " OR ".join(f'"{token}"' for token in tokens[:30])


def _sparse_search(connection: sqlite3.Connection, query: str, version: str, limit: int) -> list[tuple[str, float]]:
    expression = _fts_query(query)
    if not expression:
        return []
    try:
        rows = connection.execute(
            """SELECT child_id, bm25(child_fts, 0.0, 0.0, 0.8, 1.0) AS rank_score
            FROM child_fts WHERE child_fts MATCH ? AND version = ? ORDER BY rank_score LIMIT ?""",
            (expression, version, limit),
        ).fetchall()
    except sqlite3.OperationalError:
        rows = []
    return [(row["child_id"], -float(row["rank_score"])) for row in rows]


def hybrid_search(
    connection: sqlite3.Connection,
    query: str,
    version: str = "abstract_guided-v1",
    limit: int = 10,
    candidate_limit: int = 40,
    rrf_k: int = 60,
) -> list[SearchResult]:
    dense = _dense_search(connection, query, version, candidate_limit)
    sparse = _sparse_search(connection, query, version, candidate_limit)
    dense_rank = {child_id: index + 1 for index, (child_id, _) in enumerate(dense)}
    sparse_rank = {child_id: index + 1 for index, (child_id, _) in enumerate(sparse)}
    ids = set(dense_rank) | set(sparse_rank)
    fused = {
        child_id: (1 / (rrf_k + dense_rank[child_id]) if child_id in dense_rank else 0)
        + (1 / (rrf_k + sparse_rank[child_id]) if child_id in sparse_rank else 0)
        for child_id in ids
    }
    ranked_ids = sorted(ids, key=lambda child_id: fused[child_id], reverse=True)[:limit]
    output: list[SearchResult] = []
    for child_id in ranked_ids:
        row = connection.execute(
            """SELECT c.*, d.title FROM children c JOIN documents d ON d.document_id=c.document_id
            WHERE c.child_id=?""", (child_id,),
        ).fetchone()
        if row is None:
            continue
        output.append(SearchResult(
            child_id=child_id, parent_id=row["parent_id"], document_id=row["document_id"],
            title=row["title"], version=row["version"],
            section_path=json.loads(row["section_path_json"]), text=row["text_clean"],
            page_start=row["page_start"], page_end=row["page_end"], score=fused[child_id],
            dense_rank=dense_rank.get(child_id), sparse_rank=sparse_rank.get(child_id),
            has_anaphora=bool(row["has_anaphora"]), previous_child_id=row["previous_child_id"],
            next_child_id=row["next_child_id"],
        ))
    return output


def expand_evidence(
    connection: sqlite3.Connection,
    results: list[SearchResult],
    max_units: int = 10,
) -> list[SearchResult]:
    selected: dict[str, SearchResult] = {result.child_id: result for result in results}
    by_parent: dict[str, list[SearchResult]] = {}
    for result in results:
        by_parent.setdefault(result.parent_id, []).append(result)
    extra_ids: list[str] = []
    for result in results:
        if result.has_anaphora and result.previous_child_id:
            extra_ids.append(result.previous_child_id)
    for siblings in by_parent.values():
        if len(siblings) >= 2:
            for sibling in siblings:
                if sibling.previous_child_id:
                    extra_ids.append(sibling.previous_child_id)
                if sibling.next_child_id:
                    extra_ids.append(sibling.next_child_id)
    for child_id in extra_ids:
        if child_id in selected or len(selected) >= max_units:
            continue
        row = connection.execute(
            """SELECT c.*, d.title FROM children c JOIN documents d ON d.document_id=c.document_id
            WHERE c.child_id=?""", (child_id,),
        ).fetchone()
        if row is None:
            continue
        selected[child_id] = SearchResult(
            child_id=child_id, parent_id=row["parent_id"], document_id=row["document_id"],
            title=row["title"], version=row["version"], section_path=json.loads(row["section_path_json"]),
            text=row["text_clean"], page_start=row["page_start"], page_end=row["page_end"],
            score=0.0, has_anaphora=bool(row["has_anaphora"]),
            previous_child_id=row["previous_child_id"], next_child_id=row["next_child_id"],
        )
    return list(selected.values())[:max_units]

