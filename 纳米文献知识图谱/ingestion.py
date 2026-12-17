"""Durable PDF ingestion with explicitly enabled isolated GraphRAG indexing.

One JobStore owns one root directory. Call close() during server shutdown.
Artifacts and SQLite are entirely contained in that directory.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import threading
from datetime import datetime, timezone

try:
    from .graphrag_backend import GraphRAGBackend, BackendError
except ImportError:  # server.py can also be launched directly
    from graphrag_backend import GraphRAGBackend, BackendError

MAX_PDF_BYTES = 50 * 1024 * 1024
CHUNK_SIZE = 1600


def _now():
    return datetime.now(timezone.utc).isoformat()


def _atomic_write(path: Path, content: bytes):
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("wb") as stream:
        stream.write(content)
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


class JobStore:
    def __init__(self, root):
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.backend = GraphRAGBackend(self.root)
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._db = sqlite3.connect(self.root / "jobs.sqlite3", check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._db.execute("PRAGMA journal_mode=WAL")
        self._db.execute("""CREATE TABLE IF NOT EXISTS jobs (
            id TEXT PRIMARY KEY, filename TEXT NOT NULL, sha256 TEXT UNIQUE NOT NULL,
            size_bytes INTEGER NOT NULL, status TEXT NOT NULL, created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL, error TEXT, page_count INTEGER NOT NULL DEFAULT 0,
            chunk_count INTEGER NOT NULL DEFAULT 0, empty_pages TEXT NOT NULL DEFAULT '[]'
        )""")
        self._db.execute("UPDATE jobs SET status='queued', updated_at=? WHERE status IN ('parsing','indexing')", (_now(),))
        self._db.commit()
        self._worker = threading.Thread(target=self._run, name="pdf-ingestion", daemon=True)
        self._worker.start()
        self._wake.set()

    def _job(self, row):
        result = dict(row)
        result["empty_pages"] = json.loads(result["empty_pages"])
        folder = self.root / result["id"]
        result.update(source_path=str(folder / "source.pdf"),
                      chunks_path=str(folder / "chunks.jsonl"),
                      input_path=str(folder / "input" / "document.txt"),
                      model_configured=self.readiness()["model_configured"],
                      message={"awaiting_model_config": "PDF 已解析；等待配置实体/关系抽取模型，尚未生成知识图谱。",
                               "indexing": "GraphRAG 正在生成候选图谱。",
                               "indexed_candidate": "GraphRAG 候选图已生成，未科学验收或逐 claim 证据验证。",
                               "needs_ocr": "存在未提取到文字的页面；需要 OCR 或人工确认后再抽取图谱。"}.get(result["status"], ""))
        return result

    def get_job(self, job_id):
        with self._lock:
            row = self._db.execute("SELECT * FROM jobs WHERE id=?", (job_id,)).fetchone()
            if row is None:
                raise KeyError(job_id)
            return self._job(row)

    def list_jobs(self):
        with self._lock:
            return [self._job(row) for row in self._db.execute("SELECT * FROM jobs ORDER BY created_at DESC, id")]

    def submit_pdf(self, filename, content):
        if not isinstance(content, bytes):
            raise ValueError("PDF content must be bytes")
        if not content or len(content) > MAX_PDF_BYTES:
            raise ValueError("PDF must contain 1 byte to 50 MiB")
        name = str(filename).replace("\\", "/").rsplit("/", 1)[-1]
        name = re.sub(r'[\x00-\x1f<>:"|?*]', "_", name)[:200]
        if not name.lower().endswith(".pdf"):
            raise ValueError("Only .pdf files are supported")
        if b"%PDF-" not in content[:1024]:
            raise ValueError("Invalid PDF signature")
        digest = hashlib.sha256(content).hexdigest()
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("JobStore is closed")
            existing = self._db.execute("SELECT * FROM jobs WHERE sha256=?", (digest,)).fetchone()
            if existing:
                return self._job(existing)
            folder = self.root / digest
            folder.mkdir(exist_ok=True)
            _atomic_write(folder / "source.pdf", content)
            now = _now()
            self._db.execute("INSERT INTO jobs (id, filename, sha256, size_bytes, status, created_at, updated_at) VALUES (?,?,?,?,?,?,?)",
                             (digest, name, digest, len(content), "queued", now, now))
            self._db.commit()
            job = self.get_job(digest)
        self._wake.set()
        return job

    def retry(self, job_id):
        with self._lock:
            if self._stop.is_set():
                raise RuntimeError("JobStore is closed")
            job = self.get_job(job_id)
            if job["status"] not in ("queued", "parsing", "indexing", "indexed_candidate"):
                self._db.execute("UPDATE jobs SET status='queued', error=NULL, updated_at=? WHERE id=?", (_now(), job_id))
                self._db.commit()
            result = self.get_job(job_id)
        self._wake.set()
        return result

    def readiness(self):
        return self.backend.readiness()

    def get_graph(self, job_id):
        job = self.get_job(job_id)
        if job["status"] != "indexed_candidate":
            raise ValueError("Candidate graph is not available")
        return json.loads((self.root / job_id / "graph.json").read_text(encoding="utf-8"))

    def _update(self, job_id, **fields):
        fields["updated_at"] = _now()
        with self._lock:
            self._db.execute("UPDATE jobs SET " + ",".join(key + "=?" for key in fields) + " WHERE id=?",
                             (*fields.values(), job_id))
            self._db.commit()

    def _run(self):
        while not self._stop.is_set():
            self._wake.clear()
            with self._lock:
                row = self._db.execute("SELECT id FROM jobs WHERE status='queued' ORDER BY created_at LIMIT 1").fetchone()
            if row is None:
                self._wake.wait(1)
                continue
            job_id = row["id"]
            try:
                self._update(job_id, status="parsing", error=None)
                self._parse(job_id)
                if self.get_job(job_id)["status"] == "awaiting_model_config":
                    folder = self.root / job_id
                    has_output = all((folder / "output" / name).is_file() for name in ("entities.parquet", "relationships.parquet"))
                    if has_output or self.readiness()["model_configured"]:
                        self._update(job_id, status="indexing")
                        self.backend.run(folder)
                        self._update(job_id, status="indexed_candidate", error=None)
            except BackendError as exc:
                self._update(job_id, status="failed", error=str(exc))
            except Exception as exc:
                self._update(job_id, status="failed", error="PDF 解析或任务处理失败，请检查文件及本地运行环境。")

    def _parse(self, job_id):
        from pypdf import PdfReader
        folder = self.root / job_id
        records, pages, empty_pages = [], [], []
        with (folder / "source.pdf").open("rb") as stream:
            reader = PdfReader(stream)
            if reader.is_encrypted and not reader.decrypt(""):
                raise ValueError("Encrypted PDF requires a password; upload a decrypted copy")
            if not reader.pages:
                raise ValueError("PDF has no pages")
            for page_number, page in enumerate(reader.pages, start=1):
                text = page.extract_text() or ""
                pages.append(text)
                if not text.strip():
                    empty_pages.append(page_number)
                for offset in range(0, len(text), CHUNK_SIZE):
                    original = text[offset:offset + CHUNK_SIZE]
                    text_hash = hashlib.sha256(original.encode("utf-8")).hexdigest()
                    chunk_id = hashlib.sha256(f"{job_id}:{page_number}:{offset}:{text_hash}".encode()).hexdigest()
                    records.append({"document_id": job_id, "chunk_id": chunk_id,
                                    "sha256": text_hash, "page": page_number,
                                    "start": offset, "end": offset + len(original), "text": original})
        (folder / "input").mkdir(exist_ok=True)
        _atomic_write(folder / "chunks.jsonl", "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records).encode("utf-8"))
        _atomic_write(folder / "input" / "document.txt", "\n\n".join(f"[Page {i}]\n{text}" for i, text in enumerate(pages, 1)).encode("utf-8"))
        self._update(job_id, status="needs_ocr" if empty_pages else "awaiting_model_config",
                     page_count=len(pages), chunk_count=len(records), empty_pages=json.dumps(empty_pages))

    def close(self):
        self._stop.set()
        self._wake.set()
        self._worker.join()
        with self._lock:
            self._db.close()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
