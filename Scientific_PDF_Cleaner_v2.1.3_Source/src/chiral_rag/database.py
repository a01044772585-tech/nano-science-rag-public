from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict
from pathlib import Path

import numpy as np

from .models import AbstractSegment, ChildChunk, CleaningReport, ParentChunk, ParsedDocument
from .text import hashing_embedding


SCHEMA = """
PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    parser_backend TEXT NOT NULL,
    title TEXT NOT NULL,
    abstract TEXT NOT NULL,
    metadata_json TEXT NOT NULL,
    cleaning_report_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS abstract_segments (
    document_id TEXT NOT NULL,
    role TEXT NOT NULL,
    sentence_index INTEGER NOT NULL,
    text TEXT NOT NULL,
    PRIMARY KEY (document_id, sentence_index)
);
CREATE TABLE IF NOT EXISTS parents (
    parent_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL,
    version TEXT NOT NULL,
    section_path_json TEXT NOT NULL,
    text_raw TEXT NOT NULL,
    text_clean TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    source_unit_start INTEGER NOT NULL,
    source_unit_end INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS children (
    child_id TEXT PRIMARY KEY,
    parent_id TEXT NOT NULL,
    document_id TEXT NOT NULL,
    version TEXT NOT NULL,
    ordinal INTEGER NOT NULL,
    section_path_json TEXT NOT NULL,
    text_raw TEXT NOT NULL,
    text_clean TEXT NOT NULL,
    text_for_embedding TEXT NOT NULL,
    token_count INTEGER NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    previous_child_id TEXT,
    next_child_id TEXT,
    abstract_role TEXT NOT NULL,
    role_scores_json TEXT NOT NULL,
    has_anaphora INTEGER NOT NULL,
    figure_refs_json TEXT NOT NULL,
    numbers_json TEXT NOT NULL,
    embedding BLOB NOT NULL,
    embedding_dim INTEGER NOT NULL,
    embedding_model TEXT NOT NULL DEFAULT 'hashing-v1',
    embedding_provider TEXT NOT NULL DEFAULT 'local'
);
CREATE INDEX IF NOT EXISTS idx_children_version ON children(version);
CREATE INDEX IF NOT EXISTS idx_children_document ON children(document_id);
CREATE INDEX IF NOT EXISTS idx_children_parent ON children(parent_id);
CREATE VIRTUAL TABLE IF NOT EXISTS child_fts USING fts5(
    child_id UNINDEXED,
    version UNINDEXED,
    title,
    section,
    text,
    tokenize='unicode61 remove_diacritics 2'
);
"""


def connect(path: str | Path) -> sqlite3.Connection:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(destination)
    connection.row_factory = sqlite3.Row
    connection.executescript(SCHEMA)
    return connection


def _vector_blob(vector: np.ndarray) -> bytes:
    return np.asarray(vector, dtype=np.float32).tobytes()


def blob_vector(blob: bytes, dim: int) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32, count=dim)


def store_document(
    connection: sqlite3.Connection,
    document: ParsedDocument,
    cleaning_report: CleaningReport,
    parents: list[ParentChunk],
    children: list[ChildChunk],
    abstract_segments: list[AbstractSegment],
) -> None:
    ensure_embedding_schema(connection)
    stale_document_ids = [row[0] for row in connection.execute(
        "SELECT document_id FROM documents WHERE source_path = ? AND document_id <> ?",
        (document.source_path, document.document_id),
    )]
    for stale_id in stale_document_ids:
        stale_child_ids = [row[0] for row in connection.execute(
            "SELECT child_id FROM children WHERE document_id = ?", (stale_id,)
        )]
        connection.executemany("DELETE FROM child_fts WHERE child_id = ?", [(child_id,) for child_id in stale_child_ids])
        connection.execute("DELETE FROM children WHERE document_id = ?", (stale_id,))
        connection.execute("DELETE FROM parents WHERE document_id = ?", (stale_id,))
        connection.execute("DELETE FROM abstract_segments WHERE document_id = ?", (stale_id,))
        connection.execute("DELETE FROM documents WHERE document_id = ?", (stale_id,))
    connection.execute(
        """INSERT INTO documents VALUES (?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(document_id) DO UPDATE SET
        source_path=excluded.source_path, parser_backend=excluded.parser_backend,
        title=excluded.title, abstract=excluded.abstract, metadata_json=excluded.metadata_json,
        cleaning_report_json=excluded.cleaning_report_json""",
        (
            document.document_id, document.source_path, document.parser_backend, document.title,
            document.abstract, json.dumps(document.metadata, ensure_ascii=False),
            json.dumps(asdict(cleaning_report), ensure_ascii=False),
        ),
    )
    version = children[0].version if children else (parents[0].version if parents else None)
    if version:
        old_ids = [row[0] for row in connection.execute(
            "SELECT child_id FROM children WHERE document_id = ? AND version = ?",
            (document.document_id, version),
        )]
        connection.executemany("DELETE FROM child_fts WHERE child_id = ?", [(child_id,) for child_id in old_ids])
        connection.execute(
            "DELETE FROM children WHERE document_id = ? AND version = ?",
            (document.document_id, version),
        )
        connection.execute(
            "DELETE FROM parents WHERE document_id = ? AND version = ?",
            (document.document_id, version),
        )
    connection.executemany(
        "INSERT OR REPLACE INTO abstract_segments VALUES (?, ?, ?, ?)",
        [(document.document_id, segment.role, segment.sentence_index, segment.text) for segment in abstract_segments],
    )
    connection.executemany(
        """INSERT OR REPLACE INTO parents VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        [(
            parent.parent_id, parent.document_id, parent.version,
            json.dumps(parent.section_path, ensure_ascii=False), parent.text_raw, parent.text_clean,
            parent.token_count, parent.page_start, parent.page_end,
            parent.source_unit_start, parent.source_unit_end,
        ) for parent in parents],
    )
    for child in children:
        vector = hashing_embedding(child.text_for_embedding)
        connection.execute(
            """INSERT OR REPLACE INTO children VALUES (
            ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
            )""",
            (
                child.child_id, child.parent_id, child.document_id, child.version, child.ordinal,
                json.dumps(child.section_path, ensure_ascii=False), child.text_raw, child.text_clean,
                child.text_for_embedding, child.token_count, child.page_start, child.page_end,
                child.previous_child_id, child.next_child_id, child.abstract_role,
                json.dumps(child.role_scores, ensure_ascii=False), int(child.has_anaphora),
                json.dumps(child.figure_refs, ensure_ascii=False),
                json.dumps(child.numbers, ensure_ascii=False), _vector_blob(vector), len(vector),
                # Reserved slots keep schema migrations straightforward.
                "hashing-v1", "local",
            ),
        )
        connection.execute("DELETE FROM child_fts WHERE child_id = ?", (child.child_id,))
        connection.execute(
            "INSERT INTO child_fts(child_id, version, title, section, text) VALUES (?, ?, ?, ?, ?)",
            (
                child.child_id, child.version, document.title,
                " > ".join(child.section_path), child.text_clean,
            ),
        )
    connection.commit()


def ensure_embedding_schema(connection: sqlite3.Connection) -> None:
    columns = {row[1] for row in connection.execute("PRAGMA table_info(children)")}
    if "embedding_model" not in columns:
        connection.execute("ALTER TABLE children ADD COLUMN embedding_model TEXT NOT NULL DEFAULT 'hashing-v1'")
    if "embedding_provider" not in columns:
        connection.execute("ALTER TABLE children ADD COLUMN embedding_provider TEXT NOT NULL DEFAULT 'local'")
    connection.commit()
