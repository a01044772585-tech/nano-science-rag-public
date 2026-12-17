"""Version-bound benchmark checkpoints; never resume unknown provenance."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import sqlite3
import uuid


def _file_hash(path: Path) -> str:
    if not path.exists():
        return "missing"
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _database_hash(path: Path, *, tables: tuple[str, ...] | None = None) -> str:
    if not path.exists():
        return "missing"
    digest = hashlib.sha256()
    connection = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        connection.execute("BEGIN")  # Include committed WAL contents consistently.
        available = connection.execute(
            "SELECT name,sql FROM sqlite_master WHERE type='table' ORDER BY name"
        ).fetchall()
        for name, schema in available:
            if name.startswith("sqlite_") or (tables is not None and name not in tables):
                continue
            digest.update(json.dumps([name, schema], ensure_ascii=False).encode())
            quoted = '"' + name.replace('"', '""') + '"'
            # Hash complete rows, not only potentially stale declared hashes.
            # Sorting digests is independent of row insertion / VACUUM order.
            rows = []
            for row in connection.execute("SELECT * FROM " + quoted):
                encoded = json.dumps(list(row), ensure_ascii=False,
                    default=lambda value: {"bytes": value.hex()}, separators=(",", ":")).encode()
                rows.append(hashlib.sha256(encoded).digest())
            for row_digest in sorted(rows):
                digest.update(row_digest)
    finally:
        connection.close()
    return digest.hexdigest()


def build_evaluation_fingerprint(root: Path, cases: Path, *, endpoint: str = "",
                                 graph_root: Path | None = None) -> dict:
    root = Path(root)
    graph_root = graph_root or root.parent / "纳米文献知识图谱"
    files = sorted((root / "src/chiral_rag").rglob("*.py"))
    files += [root / "scripts/run_research_dual_drive_eval.py"]
    components = {
        "code_and_embedded_prompts": {path.relative_to(root).as_posix(): _file_hash(path)
                                      for path in files},
        "cases": _file_hash(Path(cases)),
        "prompt_assets": {path.relative_to(root).as_posix(): _file_hash(path)
                          for path in sorted((root / "data/prompt_optimization").rglob("*.json"))
                          if "history" not in path.parts},
        "retrieval": _database_hash(root / "data/retrieval/scientific_rag.sqlite", tables=(
            "documents", "chunks", "embeddings", "manual_document_pairs",
            "archived_documents", "retrieval_meta", "index_runs")),
        "graph_database": _database_hash(graph_root / "data/current_candidate.sqlite"),
        "graph_export": _file_hash(graph_root / "data/entity_explorer.json"),
        # Persist digests only: configuration can include provider credentials.
        "configuration": _file_hash(root / ".env"),
        "endpoint": endpoint,
    }
    digest = hashlib.sha256(json.dumps(components, sort_keys=True, ensure_ascii=False,
                                       separators=(",", ":")).encode()).hexdigest()
    return {"schema_version": "research-eval-fingerprint-v1", "digest": digest,
            "components": components}


def load_compatible_checkpoint(path: Path, fingerprint: dict, *, resume: bool = True) -> tuple[list, dict]:
    """Archive old bytes before a new run can overwrite an incompatible file."""
    path = Path(path)
    if not path.exists():
        return [], {"status": "new"}
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        payload = {}
    stored = payload.get("evaluation_fingerprint") if isinstance(payload, dict) else None
    if resume and stored == fingerprint and isinstance(payload.get("runs"), list):
        return list(payload["runs"]), {"status": "compatible"}
    archive = path.parent / "archive" / (path.stem + ".incompatible." + uuid.uuid4().hex + path.suffix)
    archive.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(path, archive)
    return [], {"status": "isolated", "archive": str(archive),
                "reason": "explicit_fresh_run" if not resume else "missing_or_changed_fingerprint"}
