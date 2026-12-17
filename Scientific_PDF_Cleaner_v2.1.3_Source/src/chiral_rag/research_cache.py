"""Persistent, source-versioned caches for bounded research discovery.

These caches contain derived metadata and graph retrieval results only.  They
never turn generated hypotheses into source evidence, and every key includes a
source/content version so stale values cannot be silently reused.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Mapping


CACHE_SCHEMA_VERSION = "research-artifact-cache-v1"


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _key(prefix: str, payload: Mapping[str, Any]) -> str:
    encoded = json.dumps(dict(payload), ensure_ascii=False, sort_keys=True,
                         separators=(",", ":"), default=str).encode("utf-8")
    return f"{prefix}{hashlib.sha256(encoded).hexdigest()}"


class ResearchArtifactCache:
    """Small SQLite cache shared by concurrent requests and later processes."""

    def __init__(self, path: str | Path, *, max_entries_per_kind: int = 5000):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.max_entries_per_kind = max(32, int(max_entries_per_kind))
        self._schema_lock = threading.Lock()
        self._ready = False

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path, timeout=30)
        connection.row_factory = sqlite3.Row
        if not self._ready:
            with self._schema_lock:
                if not self._ready:
                    connection.executescript("""
                    PRAGMA journal_mode=WAL;
                    PRAGMA busy_timeout=30000;
                    CREATE TABLE IF NOT EXISTS experiment_packet_cache (
                        cache_key TEXT PRIMARY KEY,
                        schema_version TEXT NOT NULL,
                        source_locator TEXT NOT NULL,
                        content_hash TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        last_accessed_at TEXT NOT NULL,
                        hit_count INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE INDEX IF NOT EXISTS idx_experiment_packet_cache_access
                        ON experiment_packet_cache(last_accessed_at);
                    CREATE TABLE IF NOT EXISTS graph_query_cache (
                        cache_key TEXT PRIMARY KEY,
                        schema_version TEXT NOT NULL,
                        graph_version TEXT NOT NULL,
                        rag_version TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        last_accessed_at TEXT NOT NULL,
                        hit_count INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE INDEX IF NOT EXISTS idx_graph_query_cache_access
                        ON graph_query_cache(last_accessed_at);
                    CREATE TABLE IF NOT EXISTS text_query_cache (
                        cache_key TEXT PRIMARY KEY,
                        schema_version TEXT NOT NULL,
                        rag_version TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        last_accessed_at TEXT NOT NULL,
                        hit_count INTEGER NOT NULL DEFAULT 0
                    );
                    CREATE INDEX IF NOT EXISTS idx_text_query_cache_access
                        ON text_query_cache(last_accessed_at);
                    CREATE TABLE IF NOT EXISTS evaluation_plan_cache (
                        cache_key TEXT PRIMARY KEY,
                        schema_version TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        created_at TEXT NOT NULL,
                        last_accessed_at TEXT NOT NULL,
                        hit_count INTEGER NOT NULL DEFAULT 0
                    );
                    """)
                    self._ready = True
        return connection

    def protocol_analysis(
        self,
        section: str,
        text: str,
        analyzer: Callable[[str, str], Mapping[str, Any]],
        *,
        analyzer_version: str,
        source_locator: str = "",
    ) -> tuple[dict[str, Any], bool]:
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        cache_key = _key("EP_", {
            "schema": CACHE_SCHEMA_VERSION,
            "analyzer": analyzer_version,
            "section": section,
            "content_hash": content_hash,
        })
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT payload_json FROM experiment_packet_cache WHERE cache_key=?",
                (cache_key,),
            ).fetchone()
            if row:
                connection.execute(
                    "UPDATE experiment_packet_cache SET last_accessed_at=?,hit_count=hit_count+1 WHERE cache_key=?",
                    (_now(), cache_key),
                )
                connection.commit()
                return json.loads(row["payload_json"]), True
        finally:
            connection.close()
        payload = dict(analyzer(section, text))
        timestamp = _now()
        connection = self.connect()
        try:
            connection.execute(
                """INSERT OR REPLACE INTO experiment_packet_cache
                (cache_key,schema_version,source_locator,content_hash,payload_json,created_at,last_accessed_at,hit_count)
                VALUES(?,?,?,?,?,?,?,COALESCE((SELECT hit_count FROM experiment_packet_cache WHERE cache_key=?),0))""",
                (cache_key, analyzer_version, source_locator, content_hash,
                 json.dumps(payload, ensure_ascii=False, separators=(",", ":"), default=str),
                 timestamp, timestamp, cache_key),
            )
            connection.commit()
            self._prune(connection, "experiment_packet_cache")
        finally:
            connection.close()
        return payload, False

    def get_graph_result(self, key_payload: Mapping[str, Any]) -> dict[str, Any] | None:
        cache_key = _key("GQ_", {"schema": CACHE_SCHEMA_VERSION, **dict(key_payload)})
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT payload_json FROM graph_query_cache WHERE cache_key=?", (cache_key,),
            ).fetchone()
            if not row:
                return None
            connection.execute(
                "UPDATE graph_query_cache SET last_accessed_at=?,hit_count=hit_count+1 WHERE cache_key=?",
                (_now(), cache_key),
            )
            connection.commit()
            return json.loads(row["payload_json"])
        finally:
            connection.close()

    def put_graph_result(
        self,
        key_payload: Mapping[str, Any],
        result: Mapping[str, Any],
        *,
        graph_version: str,
        rag_version: str,
    ) -> str:
        cache_key = _key("GQ_", {"schema": CACHE_SCHEMA_VERSION, **dict(key_payload)})
        timestamp = _now()
        connection = self.connect()
        try:
            connection.execute(
                """INSERT OR REPLACE INTO graph_query_cache
                (cache_key,schema_version,graph_version,rag_version,payload_json,created_at,last_accessed_at,hit_count)
                VALUES(?,?,?,?,?,?,?,COALESCE((SELECT hit_count FROM graph_query_cache WHERE cache_key=?),0))""",
                (cache_key, CACHE_SCHEMA_VERSION, graph_version, rag_version,
                 json.dumps(dict(result), ensure_ascii=False, separators=(",", ":"), default=str),
                 timestamp, timestamp, cache_key),
            )
            connection.commit()
            self._prune(connection, "graph_query_cache")
        finally:
            connection.close()
        return cache_key

    def get_text_result(self, key_payload: Mapping[str, Any]) -> dict[str, Any] | None:
        cache_key = _key("TQ_", {"schema": CACHE_SCHEMA_VERSION, **dict(key_payload)})
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT payload_json FROM text_query_cache WHERE cache_key=?", (cache_key,),
            ).fetchone()
            if not row:
                return None
            connection.execute(
                "UPDATE text_query_cache SET last_accessed_at=?,hit_count=hit_count+1 WHERE cache_key=?",
                (_now(), cache_key),
            )
            connection.commit()
            return json.loads(row["payload_json"])
        finally:
            connection.close()

    def put_text_result(self, key_payload: Mapping[str, Any], result: Mapping[str, Any],
                        *, rag_version: str) -> str:
        cache_key = _key("TQ_", {"schema": CACHE_SCHEMA_VERSION, **dict(key_payload)})
        timestamp = _now()
        connection = self.connect()
        try:
            connection.execute(
                """INSERT OR REPLACE INTO text_query_cache
                (cache_key,schema_version,rag_version,payload_json,created_at,last_accessed_at,hit_count)
                VALUES(?,?,?,?,?,?,COALESCE((SELECT hit_count FROM text_query_cache WHERE cache_key=?),0))""",
                (cache_key, CACHE_SCHEMA_VERSION, rag_version,
                 json.dumps(dict(result), ensure_ascii=False, separators=(",", ":"), default=str),
                 timestamp, timestamp, cache_key),
            )
            connection.commit()
            self._prune(connection, "text_query_cache")
        finally:
            connection.close()
        return cache_key

    def get_evaluation_plan(self, key_payload: Mapping[str, Any]) -> dict[str, Any] | None:
        cache_key = _key("PL_", {"schema": CACHE_SCHEMA_VERSION, **dict(key_payload)})
        connection = self.connect()
        try:
            row = connection.execute(
                "SELECT payload_json FROM evaluation_plan_cache WHERE cache_key=?", (cache_key,),
            ).fetchone()
            if not row:
                return None
            connection.execute(
                "UPDATE evaluation_plan_cache SET last_accessed_at=?,hit_count=hit_count+1 WHERE cache_key=?",
                (_now(), cache_key),
            )
            connection.commit()
            return json.loads(row["payload_json"])
        finally:
            connection.close()

    def put_evaluation_plan(self, key_payload: Mapping[str, Any], plan: Mapping[str, Any]) -> str:
        cache_key = _key("PL_", {"schema": CACHE_SCHEMA_VERSION, **dict(key_payload)})
        timestamp = _now()
        connection = self.connect()
        try:
            connection.execute(
                """INSERT OR REPLACE INTO evaluation_plan_cache
                (cache_key,schema_version,payload_json,created_at,last_accessed_at,hit_count)
                VALUES(?,?,?,?,?,COALESCE((SELECT hit_count FROM evaluation_plan_cache WHERE cache_key=?),0))""",
                (cache_key, CACHE_SCHEMA_VERSION,
                 json.dumps(dict(plan), ensure_ascii=False, separators=(",", ":"), default=str),
                 timestamp, timestamp, cache_key),
            )
            connection.commit()
            self._prune(connection, "evaluation_plan_cache")
        finally:
            connection.close()
        return cache_key

    def _prune(self, connection: sqlite3.Connection, table: str) -> None:
        count = int(connection.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        excess = count - self.max_entries_per_kind
        if excess <= 0:
            return
        connection.execute(
            f"DELETE FROM {table} WHERE cache_key IN "
            f"(SELECT cache_key FROM {table} ORDER BY last_accessed_at ASC LIMIT ?)",
            (excess,),
        )
        connection.commit()

    def stats(self) -> dict[str, Any]:
        connection = self.connect()
        try:
            return {
                "path": str(self.path),
                "schema_version": CACHE_SCHEMA_VERSION,
                "experiment_packet_cache": dict(connection.execute(
                    "SELECT COUNT(*) AS entries,COALESCE(SUM(hit_count),0) AS hits FROM experiment_packet_cache"
                ).fetchone()),
                "graph_query_cache": dict(connection.execute(
                    "SELECT COUNT(*) AS entries,COALESCE(SUM(hit_count),0) AS hits FROM graph_query_cache"
                ).fetchone()),
                "text_query_cache": dict(connection.execute(
                    "SELECT COUNT(*) AS entries,COALESCE(SUM(hit_count),0) AS hits FROM text_query_cache"
                ).fetchone()),
                "evaluation_plan_cache": dict(connection.execute(
                    "SELECT COUNT(*) AS entries,COALESCE(SUM(hit_count),0) AS hits FROM evaluation_plan_cache"
                ).fetchone()),
            }
        finally:
            connection.close()
