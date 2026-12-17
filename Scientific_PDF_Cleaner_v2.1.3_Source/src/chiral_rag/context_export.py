from __future__ import annotations

import json
from pathlib import Path

from .doi_context import doi_filename_key


DATASET_TYPES = ("single-hop", "multi-hop", "synthesis-conditions")


def export_doi_context_files(connection, output_dir: str | Path) -> dict:
    """Export one complete main+SI context under the three dataset filenames.

    The files intentionally contain an empty ``items`` list.  Questions or
    extraction records can be appended without duplicating or losing the
    canonical DOI-level context expected by downstream evaluation code.
    """
    destination = Path(output_dir).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    contexts = connection.execute(
        """SELECT context_id, doi, MAX(context_title) AS context_title
        FROM documents WHERE doi IS NOT NULL AND doi <> ''
        GROUP BY context_id, doi ORDER BY doi"""
    ).fetchall()
    written: list[str] = []
    for context in contexts:
        documents = connection.execute(
            """SELECT * FROM documents WHERE context_id=?
            ORDER BY CASE document_role WHEN 'main' THEN 0 ELSE 1 END, title""",
            (context["context_id"],),
        ).fetchall()
        document_payloads: list[dict] = []
        for document in documents:
            chunks = connection.execute(
                """SELECT chunk_id, ordinal, section_path_json, page_start, page_end,
                token_count, text_clean FROM chunks WHERE document_id=? ORDER BY ordinal""",
                (document["document_id"],),
            ).fetchall()
            chunk_payloads = [{
                "chunk_id": row["chunk_id"], "ordinal": row["ordinal"],
                "section_path": json.loads(row["section_path_json"]),
                "page_start": row["page_start"], "page_end": row["page_end"],
                "token_count": row["token_count"], "text": row["text_clean"],
            } for row in chunks]
            document_payloads.append({
                "document_id": document["document_id"],
                "role": document["document_role"], "title": document["title"],
                "source_pdf": document["source_pdf"],
                "full_text": "\n\n".join(row["text_clean"] for row in chunks),
                "chunks": chunk_payloads,
            })
        base = {
            "schema_version": "doi-context-v1",
            "doi": context["doi"], "context_id": context["context_id"],
            "title": context["context_title"], "documents": document_payloads,
        }
        prefix = doi_filename_key(context["doi"])
        for dataset_type in DATASET_TYPES:
            payload = {**base, "dataset_type": dataset_type, "items": []}
            path = destination / f"{prefix}_{dataset_type}.json"
            path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
            written.append(str(path))
    return {"context_count": len(contexts), "file_count": len(written), "files": written}
