from __future__ import annotations

import json
from pathlib import Path
from typing import Callable

from .retrieval_models import DEFAULT_EMBEDDING_MODEL, load_embedder
from .retrieval_store import (
    RETRIEVAL_SCHEMA_VERSION,
    connect_retrieval,
    import_stage1,
    pending_embedding_rows,
    retrieval_status,
    store_embeddings,
    utc_now,
)


def build_retrieval_index(
    stage1_root: str | Path,
    db_path: str | Path,
    model_id: str = DEFAULT_EMBEDDING_MODEL,
    model_revision: str = "",
    model_cache: str | Path | None = None,
    batch_size: int = 4,
    device: str = "cpu",
    skip_embeddings: bool = False,
    progress: Callable[[str], None] | None = None,
) -> dict:
    notify = progress or (lambda _: None)
    connection = connect_retrieval(db_path)
    try:
        notify("Importing stage-one chunks into SQLite/FTS5...")
        import_report = import_stage1(connection, stage1_root)
        embedded = 0
        pending = [] if skip_embeddings else pending_embedding_rows(
            connection, model_id, model_revision,
        )
        if pending:
            notify(f"Loading embedding model {model_id} on {device}...")
            embedder = load_embedder(
                model_id=model_id, cache_dir=model_cache,
                revision=model_revision, device=device,
            )
            total = len(pending)
            for start in range(0, total, batch_size):
                batch = pending[start:start + batch_size]
                vectors = embedder.encode_documents(
                    [row["embedding_text"] for row in batch], batch_size=batch_size,
                )
                store_embeddings(
                    connection, [row["chunk_id"] for row in batch], vectors,
                    model_id=model_id, model_revision=model_revision,
                )
                embedded += len(batch)
                notify(f"Embedded {min(start + len(batch), total)}/{total} chunks")
        elif not skip_embeddings:
            notify("All embeddings are current; no model inference needed.")

        status = retrieval_status(connection)
        config = {
            "stage1_root": str(Path(stage1_root).resolve()),
            "db_path": str(Path(db_path).resolve()),
            "model_id": model_id,
            "model_revision": model_revision,
            "batch_size": batch_size,
            "device": device,
            "exact_dense_search": True,
        }
        with connection:
            connection.execute(
                """INSERT INTO index_runs(
                index_version, embedding_model, model_revision, fts_tokenizer,
                chunk_count, document_count, config_json, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    RETRIEVAL_SCHEMA_VERSION, model_id if not skip_embeddings else "not-built",
                    model_revision, "unicode61 remove_diacritics 2",
                    status["chunk_count"], status["document_count"],
                    json.dumps(config, ensure_ascii=False), utc_now(),
                ),
            )
        return {
            "database": str(Path(db_path).resolve()),
            "import": import_report.to_dict(),
            "new_embeddings": embedded,
            "status": status,
            "config": config,
        }
    finally:
        connection.close()
