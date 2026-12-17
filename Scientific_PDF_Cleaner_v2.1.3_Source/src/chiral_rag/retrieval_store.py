from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import threading
import unicodedata
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

from .doi_context import (
    doi_context_id, infer_document_role, normalize_context_title, normalize_doi,
    title_match_score,
)


RETRIEVAL_SCHEMA_VERSION = "retrieval-v2-doi-context"

SCHEMA = """
PRAGMA foreign_keys = ON;
PRAGMA journal_mode = WAL;
CREATE TABLE IF NOT EXISTS retrieval_meta (
    key TEXT PRIMARY KEY,
    value TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS documents (
    document_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    doi TEXT,
    context_id TEXT NOT NULL DEFAULT '',
    document_role TEXT NOT NULL DEFAULT 'main',
    context_title TEXT NOT NULL DEFAULT '',
    source_pdf TEXT,
    source_hash TEXT NOT NULL,
    stage1_folder TEXT NOT NULL,
    pipeline_version TEXT NOT NULL,
    chunk_schema_version TEXT NOT NULL,
    imported_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS manual_document_pairs (
    supplementary_document_id TEXT PRIMARY KEY
        REFERENCES documents(document_id) ON DELETE CASCADE,
    main_document_id TEXT NOT NULL
        REFERENCES documents(document_id) ON DELETE CASCADE,
    created_at TEXT NOT NULL,
    CHECK(supplementary_document_id <> main_document_id)
);
CREATE TABLE IF NOT EXISTS chunks (
    chunk_id TEXT PRIMARY KEY,
    document_id TEXT NOT NULL REFERENCES documents(document_id) ON DELETE CASCADE,
    ordinal INTEGER NOT NULL,
    section_path_json TEXT NOT NULL,
    page_start INTEGER,
    page_end INTEGER,
    source_unit_start INTEGER NOT NULL,
    source_unit_end INTEGER NOT NULL,
    previous_chunk_id TEXT,
    next_chunk_id TEXT,
    token_count INTEGER NOT NULL,
    char_count INTEGER NOT NULL,
    text_clean TEXT NOT NULL,
    text_raw TEXT NOT NULL,
    sentence_spans_json TEXT NOT NULL,
    dominant_functions_json TEXT NOT NULL,
    boundary_objects_json TEXT NOT NULL,
    lexical_text TEXT NOT NULL,
    embedding_text TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    UNIQUE(document_id, ordinal)
);
CREATE INDEX IF NOT EXISTS idx_chunks_document ON chunks(document_id);
CREATE INDEX IF NOT EXISTS idx_chunks_ordinal ON chunks(document_id, ordinal);
CREATE TABLE IF NOT EXISTS embeddings (
    chunk_id TEXT NOT NULL REFERENCES chunks(chunk_id) ON DELETE CASCADE,
    model_id TEXT NOT NULL,
    model_revision TEXT NOT NULL DEFAULT '',
    dimension INTEGER NOT NULL,
    normalized INTEGER NOT NULL,
    vector_blob BLOB NOT NULL,
    embedding_text_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    PRIMARY KEY(chunk_id, model_id, model_revision)
);
CREATE INDEX IF NOT EXISTS idx_embeddings_model ON embeddings(model_id, model_revision);
CREATE TABLE IF NOT EXISTS index_runs (
    run_id INTEGER PRIMARY KEY AUTOINCREMENT,
    index_version TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    model_revision TEXT NOT NULL DEFAULT '',
    fts_tokenizer TEXT NOT NULL,
    chunk_count INTEGER NOT NULL,
    document_count INTEGER NOT NULL,
    config_json TEXT NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS query_logs (
    query_id TEXT PRIMARY KEY,
    query_text TEXT NOT NULL,
    retrieval_mode TEXT NOT NULL,
    parameters_json TEXT NOT NULL,
    result_json TEXT NOT NULL,
    bm25_latency_ms REAL NOT NULL,
    dense_latency_ms REAL NOT NULL,
    rerank_latency_ms REAL NOT NULL,
    total_latency_ms REAL NOT NULL,
    created_at TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS archived_documents (
    document_id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    doi TEXT,
    document_role TEXT NOT NULL,
    source_hash TEXT NOT NULL,
    stage1_folder TEXT NOT NULL,
    archive_reason TEXT NOT NULL,
    archived_at TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_archived_documents_source ON archived_documents(source_hash);
CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
    chunk_id UNINDEXED,
    title,
    section,
    lexical_text,
    tokenize='unicode61 remove_diacritics 2'
);
"""


@dataclass
class ImportReport:
    scanned_folders: int = 0
    imported_documents: int = 0
    duplicate_documents: int = 0
    imported_chunks: int = 0
    unchanged_chunks: int = 0
    removed_stale_chunks: int = 0
    skipped_folders: int = 0
    context_count: int = 0
    paired_supplements: int = 0
    unpaired_supplements: int = 0
    archived_documents_skipped: int = 0

    def to_dict(self) -> dict:
        return self.__dict__.copy()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()


_SCHEMA_LOCK = threading.Lock()
_SCHEMA_STAMP = hashlib.sha256((SCHEMA + RETRIEVAL_SCHEMA_VERSION + ":1").encode()).hexdigest()


def connect_retrieval(path: str | Path) -> sqlite3.Connection:
    destination = Path(path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(destination, timeout=15)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys = ON")
        # A cold database must enter WAL mode before parallel page requests.
        # Subsequent readers must not drop views or request a write lock.
        with _SCHEMA_LOCK:
            if connection.execute("PRAGMA journal_mode").fetchone()[0] == "wal":
                exists = connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='retrieval_meta'"
                ).fetchone()
                if exists and connection.execute(
                    "SELECT 1 FROM retrieval_meta WHERE key='schema_stamp' AND value=?",
                    (_SCHEMA_STAMP,),
                ).fetchone():
                    return connection
            _initialize_schema(connection)
        return connection
    except Exception:
        connection.close()
        raise


def _initialize_schema(connection: sqlite3.Connection) -> None:
    connection.executescript(SCHEMA)
    columns = {row[1] for row in connection.execute("PRAGMA table_info(documents)")}
    migrations = {
        "doi": "ALTER TABLE documents ADD COLUMN doi TEXT",
        "context_id": "ALTER TABLE documents ADD COLUMN context_id TEXT NOT NULL DEFAULT ''",
        "document_role": "ALTER TABLE documents ADD COLUMN document_role TEXT NOT NULL DEFAULT 'main'",
        "context_title": "ALTER TABLE documents ADD COLUMN context_title TEXT NOT NULL DEFAULT ''",
    }
    for column, statement in migrations.items():
        if column not in columns:
            connection.execute(statement)
    connection.execute(
        "UPDATE documents SET context_id='document:' || document_id WHERE context_id=''"
    )
    connection.execute(
        "UPDATE documents SET context_title=title WHERE context_title=''"
    )
    connection.execute("CREATE INDEX IF NOT EXISTS idx_documents_context ON documents(context_id)")
    connection.execute("CREATE INDEX IF NOT EXISTS idx_documents_doi ON documents(doi)")
    connection.execute("DROP VIEW IF EXISTS document_context_links")
    connection.execute(
        """CREATE VIEW document_context_links AS
        SELECT si.context_id, si.doi,
               main.document_id AS main_document_id,
               si.document_id AS supplementary_document_id
        FROM documents AS si
        JOIN documents AS main ON main.context_id = si.context_id
        WHERE si.document_role='supplementary' AND main.document_role='main'"""
    )
    connection.execute(
        "INSERT OR REPLACE INTO retrieval_meta(key, value) VALUES ('schema_version', ?)",
        (RETRIEVAL_SCHEMA_VERSION,),
    )
    connection.execute(
        "INSERT OR REPLACE INTO retrieval_meta(key, value) VALUES ('schema_stamp', ?)",
        (_SCHEMA_STAMP,),
    )
    connection.commit()


def _json(value) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def _normalize_scientific_text(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text)
    normalized = normalized.translate(str.maketrans({
        "−": "-", "–": "-", "—": "-", "×": "x", "µ": "u", "μ": "u",
    }))
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def _article_title_key(title: str) -> str:
    """Conservative exact-title key used only for main-article deduplication."""
    normalized = unicodedata.normalize("NFKC", title).casefold()
    normalized = re.sub(r"<[^>]+>", " ", normalized)
    return re.sub(r"[^0-9a-z\u4e00-\u9fff]+", "", normalized)


def _same_imported_document(candidate: dict, existing: dict) -> bool:
    if candidate["document_id"] == existing["document_id"]:
        return False
    if candidate.get('pdf_sha256') and candidate['pdf_sha256']==existing.get('pdf_sha256'):
        return True
    if candidate["source_hash"] and candidate["source_hash"] == existing.get("source_hash"):
        return True
    if candidate["document_role"] != "main" or existing.get("document_role") != "main":
        # One DOI may legitimately have several different SI files. SI files
        # are therefore deduplicated only by their extracted-content hash.
        return False
    candidate_doi = candidate.get("doi") or ""
    existing_doi = existing.get("doi") or ""
    if candidate_doi and existing_doi and candidate_doi == existing_doi:
        return True
    same_title = (
        len(_article_title_key(candidate["title"])) >= 20
        and _article_title_key(candidate["title"]) == _article_title_key(existing.get("title") or "")
    )
    # Equal titles with two different known DOIs are treated as distinct.
    return same_title and not (candidate_doi and existing_doi and candidate_doi != existing_doi)


def build_lexical_text(text: str) -> str:
    """Keep evidence untouched while adding deterministic search variants."""
    normalized = _normalize_scientific_text(text)
    variants: list[str] = [text, normalized]
    variants.append(re.sub(r"(?<=\w)[/\\@-](?=\w)", " ", normalized))
    variants.append(re.sub(r"(\d+(?:\.\d+)?)\s*%", r"\1 percent", normalized))
    variants.append(re.sub(r"(\d+(?:\.\d+)?)\s*°\s*C\b", r"\1 C", normalized, flags=re.I))
    compact = re.findall(r"\b[A-Za-z]{2,}[A-Z][A-Za-z0-9]*\b|\b[A-Z]{2,8}\b", normalized)
    if compact:
        variants.append(" ".join(compact))
    return "\n".join(dict.fromkeys(item for item in variants if item))


def build_embedding_text(
    title: str,
    section_path: list[str],
    text_clean: str,
    *,
    doi: str = "",
    document_role: str = "main",
    context_title: str = "",
    retrieval_context: str = "",
) -> str:
    section = " > ".join(section_path) or "Unsectioned"
    role_label = "Supplementary Information" if document_role == "supplementary" else "Main Article"
    context_line = f"Retrieval context: {retrieval_context.strip()}\n" if retrieval_context.strip() else ""
    return (
        f"Context title: {context_title or title}\nDOI: {doi or 'unknown'}\n"
        f"Source role: {role_label}\nDocument title: {title}\n"
        f"Section: {section}\n{context_line}Passage: {text_clean}"
    )


def chunk_retrieval_context(chunk: dict) -> str:
    """Build a short deterministic retrieval hint without changing evidence text."""
    explicit = str(chunk.get("retrieval_context") or "").strip()
    if explicit:
        return explicit
    functions = [
        str(value).strip() for value in chunk.get("dominant_functions") or []
        if str(value).strip() and str(value).strip() != "other"
    ]
    objects = sorted({
        str(value).strip()
        for values in (chunk.get("boundary_objects") or {}).values()
        for value in values
        if str(value).strip()
    })
    parts = []
    if functions:
        parts.append("Functions: " + ", ".join(dict.fromkeys(functions)))
    if objects:
        parts.append("Objects: " + ", ".join(objects))
    return "; ".join(parts)


def _validate_chunk(chunk: dict, document_id: str) -> None:
    required = {
        "chunk_id", "document_id", "ordinal", "sentence_start", "sentence_end",
        "source_unit_start", "source_unit_end", "text_raw", "text_clean",
        "token_count", "char_count", "section_path", "sentence_spans",
    }
    missing = sorted(required - set(chunk))
    if missing:
        raise ValueError(f"Chunk is missing required fields: {', '.join(missing)}")
    if chunk["document_id"] != document_id:
        raise ValueError(f"Chunk {chunk['chunk_id']} has a mismatched document_id")
    if int(chunk["char_count"]) != len(chunk["text_clean"]):
        raise ValueError(f"Chunk {chunk['chunk_id']} char_count does not match text_clean")
    for span in chunk["sentence_spans"]:
        start, end = int(span["clean_start"]), int(span["clean_end"])
        if chunk["text_clean"][start:end] != span["clean_text"]:
            raise ValueError(f"Chunk {chunk['chunk_id']} has an invalid sentence offset")


def _folder_payload(folder: Path) -> tuple[dict, list[dict]] | None:
    summary_path = folder / "00_summary.json"
    chunks_path = folder / "06_chunks.json"
    if not summary_path.exists() or not chunks_path.exists():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    from .ingest_quality import verified_identity
    identity = verified_identity(summary.get('context_title') or summary.get('title',''), summary.get('source_pdf'))
    if identity:
        summary.update(doi=identity['doi'], context_id='doi:'+identity['doi'], context_title=identity['title'])
        summary['identity_evidence'] = identity
        summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    if summary.get("database_eligible") is False:
        return None
    chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
    if not isinstance(chunks, list) or not chunks:
        return None
    from .ingest_quality import improve_folder
    summary, chunks = improve_folder(folder, summary, chunks)
    document_ids = {str(chunk.get("document_id", "")) for chunk in chunks}
    if len(document_ids) != 1 or not next(iter(document_ids)):
        raise ValueError(f"{chunks_path} must contain exactly one non-empty document_id")
    return summary, chunks


def import_stage1(
    connection: sqlite3.Connection, stage1_root: str | Path, *, folder_names: set[str] | None = None,
) -> ImportReport:
    root = Path(stage1_root).resolve()
    report = ImportReport()
    prepared: list[dict] = []
    for folder in sorted((path for path in root.iterdir() if path.is_dir()), key=lambda p: p.name.casefold()):
        if folder_names is not None and folder.name not in folder_names:
            continue
        report.scanned_folders += 1
        payload = _folder_payload(folder)
        if payload is None:
            report.skipped_folders += 1
            continue
        summary, chunks = payload
        document_id = str(chunks[0]["document_id"])
        for chunk in chunks:
            _validate_chunk(chunk, document_id)
        title = str(summary.get("title") or folder.name)
        source_pdf = str(summary.get("source_pdf") or "")
        role = str(summary.get("document_role") or infer_document_role(source_pdf, title))
        doi = normalize_doi(str(summary.get("doi") or ""))
        context_title = str(summary.get("context_title") or title)
        prepared.append({
            "folder": folder, "summary": summary, "chunks": chunks,
            "document_id": document_id, "title": title, "source_pdf": source_pdf,
            "document_role": role, "doi": doi, "context_title": context_title,
            "context_id": str(summary.get("context_id") or doi_context_id(doi, document_id)),
            "source_hash": sha256_text("\x1e".join(chunk["text_clean"] for chunk in chunks)),
        })

    # Binary identity survives cleaner/chunk-boundary changes. In-memory stat
    # caching avoids reading the same uploaded PDF for its multiple parse folders.
    pdf_digests = {}
    def pdf_digest(source):
        path=Path(source or '')
        if not path.is_file():
            return ''
        key=str(path.resolve())
        if key not in pdf_digests:
            with path.open('rb') as stream:
                pdf_digests[key]=hashlib.file_digest(stream,'sha256').hexdigest()
        return pdf_digests[key]
    for item in prepared:
        item['pdf_sha256']=pdf_digest(item['source_pdf'])

    # SI files often omit the DOI. Pair them to a main article by canonical
    # title, but only above a conservative threshold; ambiguous SI remains an
    # independent context instead of being silently attached to the wrong DOI.
    mains = [item for item in prepared if item["document_role"] == "main"]
    for item in prepared:
        if item["document_role"] != "supplementary" or item["doi"]:
            continue
        scored = sorted(
            ((title_match_score(item["context_title"], main["context_title"]), main) for main in mains),
            key=lambda pair: pair[0], reverse=True,
        )
        best_score, best_main = scored[0] if scored else (0.0, None)
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        if best_main and best_score >= 0.72 and best_score - runner_up >= 0.04:
            item["doi"] = best_main["doi"]
            item["context_id"] = best_main["context_id"]
            item["context_title"] = best_main["context_title"]
            item["matched_main"] = best_main

    # Canonicalize every SI against a main document. Explicit DOI is the
    # strongest key; title matching is only the fallback for DOI-less SI. This
    # also checks mains already in the database, so importing the two files in
    # separate sessions still creates the same relationship.
    prepared_mains_by_doi = {
        main["doi"]: main for main in mains if main["doi"]
    }
    existing_mains_by_doi = {
        str(row["doi"]): dict(row) for row in connection.execute(
            """SELECT document_id, doi, context_id, context_title
            FROM documents WHERE document_role='main' AND doi IS NOT NULL AND doi<>''"""
        )
    }
    for item in prepared:
        if item["document_role"] != "supplementary":
            continue
        main = item.pop("matched_main", None)
        if item["doi"]:
            main = prepared_mains_by_doi.get(item["doi"]) or existing_mains_by_doi.get(item["doi"]) or main
        if main:
            item["doi"] = main.get("doi") or item["doi"]
            item["context_id"] = main["context_id"]
            item["context_title"] = main["context_title"]
            report.paired_supplements += 1
        else:
            report.unpaired_supplements += 1

    # Apply durable manual relationships before chunks are upserted. Previously
    # a DOI-less SI was first written with its standalone context and then
    # rewritten to the manual context below. That needless toggle invalidated
    # hundreds of otherwise-current embeddings on every single-file import.
    manual_contexts = {
        str(row["supplementary_document_id"]): dict(row)
        for row in connection.execute(
            """SELECT p.supplementary_document_id, m.doi, m.context_id,
                      m.context_title, m.title
               FROM manual_document_pairs AS p
               JOIN documents AS m ON m.document_id=p.main_document_id
               WHERE m.document_role='main'"""
        )
    }
    for item in prepared:
        manual = manual_contexts.get(item["document_id"])
        if manual and item["document_role"] == "supplementary":
            item["doi"] = manual.get("doi") or ""
            item["context_id"] = manual["context_id"]
            item["context_title"] = manual.get("context_title") or manual["title"]

    archived_rows = connection.execute(
        "SELECT document_id, source_hash, stage1_folder FROM archived_documents"
    ).fetchall()
    archived_ids = {str(row["document_id"]) for row in archived_rows}
    archived_hashes = {str(row["source_hash"]) for row in archived_rows}
    archived_folders = {str(row["stage1_folder"]) for row in archived_rows}
    known_documents = [
        dict(row) for row in connection.execute(
            """SELECT document_id, title, doi, document_role, source_hash, source_pdf
            FROM documents ORDER BY imported_at, document_id"""
        )
    ]
    for existing in known_documents:
        existing['pdf_sha256']=pdf_digest(existing.get('source_pdf'))
    seen_stage_document_ids: set[str] = set()
    imported_contexts: set[str] = set()
    for item in prepared:
        folder, summary, chunks = item["folder"], item["summary"], item["chunks"]
        document_id, title = item["document_id"], item["title"]
        source_hash = item["source_hash"]
        if (
            document_id in archived_ids
            or source_hash in archived_hashes
            or str(folder) in archived_folders
        ):
            report.archived_documents_skipped += 1
            continue
        if document_id in seen_stage_document_ids:
            report.duplicate_documents += 1
            continue
        seen_stage_document_ids.add(document_id)

        # A corrected parse can change the title and therefore document_id
        # while retaining the same stage-one folder/source PDF. Remove the old
        # identity before upserting the replacement; otherwise the database can
        # show one physical PDF simultaneously as a main article and as SI.
        # This replacement must run before DOI/title/content deduplication: a
        # targeted OCR of the same physical document is a newer parse, not a
        # duplicate that should leave the older chunks active.
        replaced_rows = connection.execute(
            """SELECT document_id FROM documents
               WHERE stage1_folder=? AND document_id<>?""",
            (str(folder), document_id),
        ).fetchall()
        for replaced in replaced_rows:
            replaced_id = str(replaced["document_id"])
            replaced_chunk_ids = [
                str(row["chunk_id"]) for row in connection.execute(
                    "SELECT chunk_id FROM chunks WHERE document_id=?", (replaced_id,),
                )
            ]
            with connection:
                if replaced_chunk_ids:
                    connection.executemany(
                        "DELETE FROM chunks_fts WHERE chunk_id=?",
                        [(chunk_id,) for chunk_id in replaced_chunk_ids],
                    )
                connection.execute("DELETE FROM documents WHERE document_id=?", (replaced_id,))
            report.removed_stale_chunks += len(replaced_chunk_ids)
        if replaced_rows:
            replaced_ids = {str(row["document_id"]) for row in replaced_rows}
            known_documents = [
                existing for existing in known_documents
                if str(existing["document_id"]) not in replaced_ids
            ]

        if any(_same_imported_document(item, existing) for existing in known_documents):
            report.duplicate_documents += 1
            continue

        existing_row = connection.execute(
            """SELECT source_hash, doi, context_id, context_title, document_role,
                      pipeline_version, chunk_schema_version
               FROM documents WHERE document_id=?""",
            (document_id,),
        ).fetchone()
        if (
            existing_row is not None
            and str(existing_row["source_hash"] or "") == source_hash
            and str(existing_row["doi"] or "") == str(item["doi"] or "")
            and str(existing_row["context_id"] or "") == str(item["context_id"] or "")
            and str(existing_row["context_title"] or "") == str(item["context_title"] or "")
            and str(existing_row["document_role"] or "") == str(item["document_role"] or "")
            and str(existing_row["pipeline_version"] or "") == str(summary.get("pipeline_version", ""))
            and str(existing_row["chunk_schema_version"] or "") == str(summary.get("chunk_schema_version", ""))
        ):
            # True incremental no-op: do not rewrite every chunk and FTS row.
            report.unchanged_chunks += len(chunks)
            report.imported_documents += 1
            imported_contexts.add(item["context_id"])
            continue

        old_hashes = {
            row["chunk_id"]: row["content_hash"] for row in connection.execute(
                "SELECT chunk_id, content_hash FROM chunks WHERE document_id = ?", (document_id,),
            )
        }
        new_ids = {str(chunk["chunk_id"]) for chunk in chunks}
        stale_ids = sorted(set(old_hashes) - new_ids)
        with connection:
            connection.execute(
                """INSERT INTO documents (
                document_id, title, doi, context_id, document_role, context_title,
                source_pdf, source_hash, stage1_folder, pipeline_version,
                chunk_schema_version, imported_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(document_id) DO UPDATE SET
                title=excluded.title, doi=excluded.doi, context_id=excluded.context_id,
                document_role=excluded.document_role, context_title=excluded.context_title,
                source_pdf=excluded.source_pdf,
                source_hash=excluded.source_hash, stage1_folder=excluded.stage1_folder,
                pipeline_version=excluded.pipeline_version,
                chunk_schema_version=excluded.chunk_schema_version,
                imported_at=excluded.imported_at""",
                (
                    document_id, title, item["doi"] or None, item["context_id"],
                    item["document_role"], item["context_title"],
                    summary.get("source_pdf"), source_hash, str(folder),
                    str(summary.get("pipeline_version", "")),
                    str(summary.get("chunk_schema_version", "")), utc_now(),
                ),
            )
            if stale_ids:
                connection.executemany(
                    "DELETE FROM chunks_fts WHERE chunk_id = ?", [(item,) for item in stale_ids]
                )
                connection.executemany(
                    "DELETE FROM chunks WHERE chunk_id = ?", [(item,) for item in stale_ids]
                )
                report.removed_stale_chunks += len(stale_ids)
            for chunk in chunks:
                section_path = list(chunk.get("section_path") or [])
                text_clean = str(chunk["text_clean"])
                retrieval_context = chunk_retrieval_context(chunk)
                embedding_text = build_embedding_text(
                    title, section_path, text_clean, doi=item["doi"],
                    document_role=item["document_role"], context_title=item["context_title"],
                    retrieval_context=retrieval_context,
                )
                lexical_text = build_lexical_text(
                    f"{item['context_title']} {item['doi']} {item['document_role']}\n"
                    f"{retrieval_context}\n{text_clean}"
                )
                content_hash = sha256_text(_json({
                    "text_clean": text_clean, "text_raw": chunk["text_raw"],
                    "section_path": section_path, "page_start": chunk.get("page_start"),
                    "page_end": chunk.get("page_end"), "retrieval_context": retrieval_context,
                }))
                unchanged = old_hashes.get(chunk["chunk_id"]) == content_hash
                connection.execute(
                    """INSERT INTO chunks VALUES (
                    ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?
                    ) ON CONFLICT(chunk_id) DO UPDATE SET
                    document_id=excluded.document_id, ordinal=excluded.ordinal,
                    section_path_json=excluded.section_path_json,
                    page_start=excluded.page_start, page_end=excluded.page_end,
                    source_unit_start=excluded.source_unit_start,
                    source_unit_end=excluded.source_unit_end,
                    previous_chunk_id=excluded.previous_chunk_id,
                    next_chunk_id=excluded.next_chunk_id,
                    token_count=excluded.token_count, char_count=excluded.char_count,
                    text_clean=excluded.text_clean, text_raw=excluded.text_raw,
                    sentence_spans_json=excluded.sentence_spans_json,
                    dominant_functions_json=excluded.dominant_functions_json,
                    boundary_objects_json=excluded.boundary_objects_json,
                    lexical_text=excluded.lexical_text,
                    embedding_text=excluded.embedding_text,
                    content_hash=excluded.content_hash""",
                    (
                        chunk["chunk_id"], document_id, int(chunk["ordinal"]), _json(section_path),
                        chunk.get("page_start"), chunk.get("page_end"),
                        int(chunk["source_unit_start"]), int(chunk["source_unit_end"]),
                        chunk.get("previous_chunk_id"), chunk.get("next_chunk_id"),
                        int(chunk["token_count"]), int(chunk["char_count"]),
                        text_clean, str(chunk["text_raw"]), _json(chunk["sentence_spans"]),
                        _json(chunk.get("dominant_functions", [])),
                        _json(chunk.get("boundary_objects", {})), lexical_text,
                        embedding_text, content_hash,
                    ),
                )
                connection.execute("DELETE FROM chunks_fts WHERE chunk_id = ?", (chunk["chunk_id"],))
                connection.execute(
                    "INSERT INTO chunks_fts(chunk_id, title, section, lexical_text) VALUES (?, ?, ?, ?)",
                    (
                        chunk["chunk_id"],
                        f"{item['context_title']} [{item['document_role']}] {item['doi']}",
                        " > ".join(section_path), lexical_text,
                    ),
                )
                if unchanged:
                    report.unchanged_chunks += 1
                else:
                    report.imported_chunks += 1
                    connection.execute("DELETE FROM embeddings WHERE chunk_id = ?", (chunk["chunk_id"],))
        report.imported_documents += 1
        imported_contexts.add(item["context_id"])
        known_documents.append({
            "document_id": document_id, "title": title, "doi": item["doi"],
            "document_role": item["document_role"], "source_hash": source_hash,
        })
    # Manual pairings are durable overrides. Reapply them after every stage-one
    # scan because the source summary of a DOI-less SI still contains its old
    # independent context_id.
    apply_manual_document_pairs(connection)
    report.context_count = len(imported_contexts)
    return report


def store_embeddings(
    connection: sqlite3.Connection,
    chunk_ids: list[str],
    vectors: np.ndarray,
    model_id: str,
    model_revision: str = "",
) -> None:
    matrix = np.asarray(vectors, dtype=np.float32)
    if matrix.ndim != 2 or matrix.shape[0] != len(chunk_ids):
        raise ValueError("Embedding matrix shape does not match chunk IDs")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    matrix = matrix / np.where(norms == 0, 1, norms)
    text_hashes = {
        row["chunk_id"]: sha256_text(row["embedding_text"])
        for row in connection.execute(
            f"SELECT chunk_id, embedding_text FROM chunks WHERE chunk_id IN ({','.join('?' for _ in chunk_ids)})",
            chunk_ids,
        )
    } if chunk_ids else {}
    with connection:
        connection.executemany(
            """INSERT OR REPLACE INTO embeddings VALUES (?, ?, ?, ?, 1, ?, ?, ?)""",
            [
                (
                    chunk_id, model_id, model_revision, int(matrix.shape[1]),
                    matrix[index].tobytes(), text_hashes[chunk_id], utc_now(),
                )
                for index, chunk_id in enumerate(chunk_ids)
            ],
        )


def pending_embedding_rows(
    connection: sqlite3.Connection, model_id: str, model_revision: str = "",
) -> list[sqlite3.Row]:
    """SQLite has no built-in sha256; compare hashes in Python."""
    rows = connection.execute(
        """SELECT c.chunk_id, c.embedding_text, e.embedding_text_hash
        FROM chunks c LEFT JOIN embeddings e ON e.chunk_id = c.chunk_id
          AND e.model_id = ? AND e.model_revision = ?
        ORDER BY c.document_id, c.ordinal""",
        (model_id, model_revision),
    ).fetchall()
    return [row for row in rows if row["embedding_text_hash"] != sha256_text(row["embedding_text"])]


def load_embedding_matrix(
    connection: sqlite3.Connection, model_id: str, model_revision: str = "",
) -> tuple[list[str], np.ndarray]:
    rows = connection.execute(
        """SELECT e.chunk_id, e.dimension, e.vector_blob
        FROM embeddings e JOIN chunks c ON c.chunk_id = e.chunk_id
        WHERE e.model_id = ? AND e.model_revision = ?
        ORDER BY c.document_id, c.ordinal""",
        (model_id, model_revision),
    ).fetchall()
    if not rows:
        return [], np.empty((0, 0), dtype=np.float32)
    dimensions = {int(row["dimension"]) for row in rows}
    if len(dimensions) != 1:
        raise ValueError("Stored embeddings have inconsistent dimensions")
    dimension = next(iter(dimensions))
    matrix = np.vstack([
        np.frombuffer(row["vector_blob"], dtype=np.float32, count=dimension) for row in rows
    ])
    return [row["chunk_id"] for row in rows], matrix


def _apply_manual_pair(
    connection: sqlite3.Connection, supplementary: sqlite3.Row, main: sqlite3.Row,
) -> int:
    """Apply one persisted main/SI relationship and invalidate stale vectors."""
    connection.execute(
        """UPDATE documents SET doi=?, context_id=?, context_title=?
        WHERE document_id=?""",
        (
            main["doi"], main["context_id"], main["context_title"] or main["title"],
            supplementary["document_id"],
        ),
    )
    chunks = connection.execute(
        """SELECT chunk_id, section_path_json, text_clean, embedding_text, lexical_text,
                  dominant_functions_json, boundary_objects_json
        FROM chunks WHERE document_id=? ORDER BY ordinal""",
        (supplementary["document_id"],),
    ).fetchall()
    changed_chunk_ids: list[str] = []
    for chunk in chunks:
        section_path = json.loads(chunk["section_path_json"] or "[]")
        retrieval_context = chunk_retrieval_context({
            "dominant_functions": json.loads(chunk["dominant_functions_json"] or "[]"),
            "boundary_objects": json.loads(chunk["boundary_objects_json"] or "{}"),
        })
        lexical_text = build_lexical_text(
            f"{main['context_title'] or main['title']} {main['doi'] or ''} supplementary\n"
            f"{retrieval_context}\n{chunk['text_clean']}"
        )
        embedding_text = build_embedding_text(
            supplementary["title"], section_path, chunk["text_clean"],
            doi=main["doi"] or "", document_role="supplementary",
            context_title=main["context_title"] or main["title"],
            retrieval_context=retrieval_context,
        )
        embedding_changed = str(chunk["embedding_text"] or "") != embedding_text
        lexical_changed = str(chunk["lexical_text"] or "") != lexical_text
        if embedding_changed or lexical_changed:
            connection.execute(
                "UPDATE chunks SET lexical_text=?, embedding_text=? WHERE chunk_id=?",
                (lexical_text, embedding_text, chunk["chunk_id"]),
            )
        if embedding_changed:
            changed_chunk_ids.append(str(chunk["chunk_id"]))
        if lexical_changed:
            connection.execute("DELETE FROM chunks_fts WHERE chunk_id=?", (chunk["chunk_id"],))
            connection.execute(
                """INSERT INTO chunks_fts(chunk_id, title, section, lexical_text)
                VALUES (?, ?, ?, ?)""",
                (
                    chunk["chunk_id"],
                    f"{main['context_title'] or main['title']} [supplementary] {main['doi'] or ''}",
                    " > ".join(section_path), lexical_text,
                ),
            )
    if changed_chunk_ids:
        connection.executemany(
            "DELETE FROM embeddings WHERE chunk_id=?",
            [(chunk_id,) for chunk_id in changed_chunk_ids],
        )
    return len(changed_chunk_ids)


def apply_manual_document_pairs(connection: sqlite3.Connection) -> int:
    """Reapply durable manual pair overrides after an incremental reimport."""
    rows = connection.execute(
        """SELECT p.supplementary_document_id, p.main_document_id
        FROM manual_document_pairs AS p ORDER BY p.supplementary_document_id"""
    ).fetchall()
    applied = 0
    with connection:
        for pair in rows:
            supplementary = connection.execute(
                "SELECT * FROM documents WHERE document_id=? AND document_role='supplementary'",
                (pair["supplementary_document_id"],),
            ).fetchone()
            main = connection.execute(
                "SELECT * FROM documents WHERE document_id=? AND document_role='main'",
                (pair["main_document_id"],),
            ).fetchone()
            if supplementary is not None and main is not None:
                _apply_manual_pair(connection, supplementary, main)
                applied += 1
    return applied


def pair_supplementary_document(
    connection: sqlite3.Connection, supplementary_document_id: str, main_document_id: str,
) -> dict:
    """Persist and apply a user-selected SI-to-main relationship."""
    supplementary_document_id = supplementary_document_id.strip()
    main_document_id = main_document_id.strip()
    if not supplementary_document_id or not main_document_id:
        raise ValueError("必须同时选择SI和正文")
    supplementary = connection.execute(
        "SELECT * FROM documents WHERE document_id=?", (supplementary_document_id,),
    ).fetchone()
    main = connection.execute(
        "SELECT * FROM documents WHERE document_id=?", (main_document_id,),
    ).fetchone()
    if supplementary is None:
        raise ValueError("未找到所选SI")
    if main is None:
        raise ValueError("未找到所选正文")
    if supplementary["document_role"] != "supplementary":
        raise ValueError("被配对文件不是SI")
    if main["document_role"] != "main":
        raise ValueError("目标文件不是正文")
    with connection:
        connection.execute(
            """INSERT INTO manual_document_pairs(
            supplementary_document_id, main_document_id, created_at
            ) VALUES (?, ?, ?)
            ON CONFLICT(supplementary_document_id) DO UPDATE SET
            main_document_id=excluded.main_document_id, created_at=excluded.created_at""",
            (supplementary_document_id, main_document_id, utc_now()),
        )
        invalidated = _apply_manual_pair(connection, supplementary, main)
    return {
        "supplementary_document_id": supplementary_document_id,
        "main_document_id": main_document_id,
        "doi": main["doi"] or "",
        "context_id": main["context_id"],
        "context_title": main["context_title"] or main["title"],
        "invalidated_embedding_count": invalidated,
    }


def document_catalog(connection: sqlite3.Connection) -> list[dict]:
    """Return every imported article/SI and its effective pairing state."""
    rows = connection.execute(
        """SELECT d.document_id, d.title, d.doi, d.context_id, d.document_role,
        d.context_title, d.source_pdf, d.imported_at, COUNT(c.chunk_id) AS chunk_count,
        p.main_document_id AS manual_main_document_id,
        CASE WHEN d.document_role='supplementary' THEN COALESCE(
            p.main_document_id,
            (SELECT MIN(m.document_id) FROM documents AS m
             WHERE m.document_role='main' AND m.context_id=d.context_id)
        ) END AS main_document_id
        FROM documents AS d
        LEFT JOIN chunks AS c ON c.document_id=d.document_id
        LEFT JOIN manual_document_pairs AS p
          ON p.supplementary_document_id=d.document_id
        GROUP BY d.document_id
        ORDER BY CASE d.document_role WHEN 'main' THEN 0 ELSE 1 END,
                 LOWER(COALESCE(d.context_title, d.title)), LOWER(d.title)"""
    ).fetchall()
    return [
        {
            **dict(row),
            "paired": bool(row["main_document_id"]),
            "pairing_source": "manual" if row["manual_main_document_id"] else (
                "automatic" if row["main_document_id"] else "unpaired"
            ),
        }
        for row in rows
    ]


def archive_document(connection: sqlite3.Connection, document_id: str, reason: str) -> dict:
    """Remove one active duplicate from retrieval while retaining an audit record."""
    document_id = document_id.strip()
    if not document_id:
        raise ValueError("缺少待归档的文献 ID")
    row = connection.execute(
        "SELECT * FROM documents WHERE document_id=?", (document_id,)
    ).fetchone()
    if row is None:
        raise ValueError("未找到待归档文献")
    chunk_ids = [
        str(item["chunk_id"]) for item in connection.execute(
            "SELECT chunk_id FROM chunks WHERE document_id=?", (document_id,)
        )
    ]
    with connection:
        connection.execute(
            """INSERT OR REPLACE INTO archived_documents(
            document_id, title, doi, document_role, source_hash, stage1_folder,
            archive_reason, archived_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                row["document_id"], row["title"], row["doi"], row["document_role"],
                row["source_hash"], row["stage1_folder"], reason.strip() or "人工确认重复",
                utc_now(),
            ),
        )
        if chunk_ids:
            connection.executemany(
                "DELETE FROM chunks_fts WHERE chunk_id=?", [(chunk_id,) for chunk_id in chunk_ids]
            )
        connection.execute("DELETE FROM documents WHERE document_id=?", (document_id,))
    return {
        "document_id": document_id, "title": row["title"], "chunk_count": len(chunk_ids),
        "archive_reason": reason.strip() or "人工确认重复",
    }


def database_browser(
    connection: sqlite3.Connection, document_id: str = "", term: str = "", offset: int = 0,
    limit: int = 50,
) -> dict:
    """Return human-readable records only; this function never calls a model."""
    limit = min(max(int(limit), 1), 100)
    offset = max(int(offset), 0)
    term = term.strip()
    where, values = [], []
    if document_id:
        where.append("c.document_id=?")
        values.append(document_id)
    if term:
        like = f"%{term}%"
        where.append("(d.title LIKE ? OR d.doi LIKE ? OR c.chunk_id LIKE ? OR c.text_clean LIKE ? OR c.section_path_json LIKE ?)")
        values.extend([like, like, like, like, like])
    predicate = f"WHERE {' AND '.join(where)}" if where else ""
    total = connection.execute(
        f"SELECT COUNT(*) FROM chunks AS c JOIN documents AS d ON d.document_id=c.document_id {predicate}",
        values,
    ).fetchone()[0]
    rows = connection.execute(
        f"""SELECT c.chunk_id, c.document_id, c.ordinal, c.section_path_json, c.page_start,
        c.page_end, c.token_count, c.char_count, c.text_clean, d.title, d.doi,
        d.document_role, d.context_title
        FROM chunks AS c JOIN documents AS d ON d.document_id=c.document_id
        {predicate} ORDER BY d.context_title, d.document_role, c.ordinal LIMIT ? OFFSET ?""",
        [*values, limit, offset],
    ).fetchall()
    archived = connection.execute(
        "SELECT document_id, title, doi, document_role, archive_reason, archived_at FROM archived_documents ORDER BY archived_at DESC"
    ).fetchall()
    return {
        "documents": document_catalog(connection),
        "chunks": [
            {**dict(row), "section_path": json.loads(row["section_path_json"] or "[]")}
            for row in rows
        ],
        "total_chunks": int(total), "offset": offset, "limit": limit,
        "archived_documents": [dict(row) for row in archived],
    }


def retrieval_status(connection: sqlite3.Connection) -> dict:
    documents = connection.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    contexts = connection.execute("SELECT COUNT(DISTINCT context_id) FROM documents").fetchone()[0]
    supplementary = connection.execute(
        "SELECT COUNT(*) FROM documents WHERE document_role='supplementary'"
    ).fetchone()[0]
    linked_supplementary = connection.execute(
        "SELECT COUNT(DISTINCT supplementary_document_id) FROM document_context_links"
    ).fetchone()[0]
    unpaired_supplementary = supplementary - linked_supplementary
    chunks = connection.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
    fts_rows = connection.execute("SELECT COUNT(*) FROM chunks_fts").fetchone()[0]
    archived_documents = connection.execute("SELECT COUNT(*) FROM archived_documents").fetchone()[0]
    embedding_rows = connection.execute(
        "SELECT model_id, model_revision, dimension, COUNT(*) AS n FROM embeddings GROUP BY 1,2,3 ORDER BY 1,2"
    ).fetchall()
    return {
        "schema_version": connection.execute(
            "SELECT value FROM retrieval_meta WHERE key='schema_version'"
        ).fetchone()[0],
        "document_count": documents, "context_count": contexts,
        "supplementary_count": supplementary,
        "linked_supplementary_count": linked_supplementary,
        "unpaired_supplementary_count": unpaired_supplementary,
        "chunk_count": chunks,
        "archived_document_count": archived_documents,
        "fts_count": fts_rows,
        "embeddings": [dict(row) for row in embedding_rows],
    }
