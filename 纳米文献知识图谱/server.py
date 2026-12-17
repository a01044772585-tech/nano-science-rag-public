from __future__ import annotations

import argparse
import hashlib
import json
import mimetypes
import re
import secrets
import sqlite3
import subprocess
import sys
import threading
import time
import webbrowser
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse, unquote
from urllib.request import Request, urlopen
from urllib.error import HTTPError, URLError


APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
DEFAULT_DB = APP_DIR / "data" / "current_candidate.sqlite"
DEFAULT_RAG_DB = APP_DIR.parent / "Scientific_PDF_Cleaner_v2.1.3_Source" / "data" / "retrieval" / "scientific_rag.sqlite"
RAG_API_ROOT = "http://127.0.0.1:8765"


def post_rag_json(route: str, payload: dict, timeout: int = 900) -> dict:
    """Call the local RAG service without exposing its API key to the browser."""
    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = Request(
        RAG_API_ROOT + route,
        data=body,
        headers={"Content-Type": "application/json; charset=utf-8"},
        method="POST",
    )
    try:
        with urlopen(request, timeout=timeout) as response:
            return json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")
        raise ValueError(f"RAG 返回 {exc.code}：{detail[:500]}") from exc
    except URLError as exc:
        raise ConnectionError("科研 RAG 服务未启动，请先打开桌面的科研文献 RAG 工作台") from exc


def connect_readonly(path: Path) -> sqlite3.Connection:
    uri = f"file:{path.resolve().as_posix()}?mode=ro&cache=private"
    con = sqlite3.connect(uri, uri=True, timeout=5)
    con.row_factory = sqlite3.Row
    con.execute("PRAGMA query_only=ON")
    con.execute("PRAGMA busy_timeout=5000")
    return con


def table_exists(con: sqlite3.Connection, name: str) -> bool:
    return con.execute(
        "select 1 from sqlite_master where name=? and type in ('table','view')", (name,)
    ).fetchone() is not None


def projection_version(path: Path) -> str:
    con = connect_readonly(path)
    try:
        row = con.execute("select value from nk_graph_meta where key='summary'").fetchone()
        meta = json.loads(row[0]) if row else {}
        return str(meta.get("input_fingerprint") or meta.get("source_digest") or "unknown")
    finally:
        con.close()


def _snapshot_version() -> str:
    """Read only the metadata prefix instead of parsing the 50+ MB snapshot."""
    path = APP_DIR / "data" / "entity_explorer.json"
    try:
        with path.open("rb") as stream:
            prefix = stream.read(256 * 1024).decode("utf-8", errors="ignore")
        match = re.search(r'"source_fingerprint"\s*:\s*"([0-9a-f]+)"', prefix)
        return match.group(1) if match else "unknown"
    except OSError:
        return "missing"


class SnapshotRefresher:
    """Refresh the heavy standalone snapshot off the HTTP request threads.

    A new projection remains readable immediately through SQLite/WAL.  The
    50+ MB offline page is rebuilt in a daemon thread and published by atomic
    rename, so readers never observe a half-written file.
    """

    def __init__(self, db_path: Path):
        self.db_path = db_path.resolve()
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._state = "starting"
        self._error = None
        self._current_version = "unknown"
        self._snapshot_version = _snapshot_version()
        self._thread = threading.Thread(target=self._run, name="graph-snapshot-refresh", daemon=True)
        self._thread.start()

    def status(self) -> dict:
        with self._lock:
            return {
                "state": self._state,
                "projection_version": self._current_version,
                "snapshot_version": self._snapshot_version,
                "error": self._error,
            }

    def _set(self, **values) -> None:
        with self._lock:
            for key, value in values.items():
                setattr(self, "_" + key, value)

    def _refresh(self, expected_version: str) -> None:
        commands = [
            [sys.executable, str(APP_DIR / "build_entity_explorer.py"), "--db", str(self.db_path)],
            [sys.executable, str(APP_DIR / "build_entity_projection.py")],
            [sys.executable, str(APP_DIR / "export_entity_page.py")],
        ]
        for command in commands:
            subprocess.run(command, cwd=APP_DIR, check=True, timeout=900,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        actual = _snapshot_version()
        if actual != expected_version:
            raise RuntimeError("新快照指纹与活动投影不一致")
        self._set(snapshot_version=actual)

    def _run(self) -> None:
        while not self._stop.is_set():
            try:
                current = projection_version(self.db_path)
                snapshot = _snapshot_version()
                self._set(current_version=current, snapshot_version=snapshot)
                if current not in {"unknown", "missing"} and current != snapshot:
                    self._set(state="refreshing", error=None)
                    self._refresh(current)
                self._set(state="ready", error=None)
            except (OSError, sqlite3.Error, subprocess.SubprocessError, RuntimeError) as exc:
                self._set(state="waiting", error=f"{type(exc).__name__}: {exc}"[:500])
            self._stop.wait(2)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)


def graph_from_db(db_path: Path) -> dict:
    con = connect_readonly(db_path)
    if table_exists(con, "record") and table_exists(con, "support"):
        from candidate_graph import project
        try:
            return project(con, db_path)
        finally:
            con.close()
    nodes: dict[str, dict] = {}
    edges: list[dict] = []
    corpus = {
        "paper_count": 0,
        "document_count": 0,
        "entity_count": 0,
        "named_entity_count": 0,
        "accepted_entity_count": 0,
        "duplicate_normalized_name_groups": 0,
    }

    def nid(kind: str, raw: str | None) -> str | None:
        return f"{kind}:{raw}" if raw else None

    def add_node(kind: str, raw: str | None, label: str | None, **details) -> str | None:
        if not raw:
            return None
        node_id = nid(kind, raw)
        if node_id not in nodes:
            nodes[node_id] = {
                "id": node_id,
                "raw_id": raw,
                "label": label or raw,
                "type": kind,
                "details": details,
            }
        else:
            nodes[node_id]["details"].update({k: v for k, v in details.items() if v is not None})
        return node_id

    def add_edge(source: str | None, target: str | None, relation: str, **details) -> None:
        if source and target and source != target:
            edges.append(
                {
                    "id": f"e{len(edges)}",
                    "source": source,
                    "target": target,
                    "relation": relation,
                    "details": details,
                }
            )

    if table_exists(con, "document_version"):
        corpus["paper_count"] = con.execute(
            "select count(distinct doi) from document_version where active=1 and doi is not null"
        ).fetchone()[0]
        corpus["document_count"] = con.execute(
            "select count(*) from document_version where active=1"
        ).fetchone()[0]

    if table_exists(con, "entity"):
        entity_status = con.execute(
            "select count(*) as total, "
            "sum(case when normalized_name is not null and trim(normalized_name)<>'' then 1 else 0 end) as named, "
            "sum(case when lower(resolution_status) in ('accepted','resolved','canonical') then 1 else 0 end) as accepted "
            "from entity"
        ).fetchone()
        corpus["entity_count"] = entity_status["total"] or 0
        corpus["named_entity_count"] = entity_status["named"] or 0
        corpus["accepted_entity_count"] = entity_status["accepted"] or 0
        corpus["duplicate_normalized_name_groups"] = con.execute(
            "select count(*) from (select normalized_name from entity "
            "where normalized_name is not null and trim(normalized_name)<>'' "
            "group by normalized_name having count(*)>1)"
        ).fetchone()[0]

    if table_exists(con, "experiment"):
        for r in con.execute("select * from experiment"):
            add_node("experiment", r["experiment_id"], r["local_label"], review_status=r["review_status"])

    if table_exists(con, "sample"):
        for r in con.execute("select * from sample"):
            s = add_node("sample", r["sample_id"], r["local_label"], review_status=r["review_status"])
            add_edge(s, nid("experiment", r["experiment_id"]), "belongs_to_experiment")

    if table_exists(con, "kg_step"):
        for r in con.execute("select * from kg_step"):
            s = add_node("step", r["step_id"], r["label"], chunk_id=r["chunk_id"])
            add_edge(s, nid("experiment", r["experiment_id"]), "step_of")

    if table_exists(con, "entity"):
        for r in con.execute("select * from entity"):
            add_node(
                "entity",
                r["entity_id"],
                r["canonical_name"],
                entity_type=r["entity_type"],
                resolution_status=r["resolution_status"],
            )

    record_table = "kg_current_typed_record" if table_exists(con, "kg_current_typed_record") else "kg_typed_record"
    if table_exists(con, record_table):
        for r in con.execute(f"select * from {record_table}"):
            try:
                props = json.loads(r["properties_json"] or "{}")
            except json.JSONDecodeError:
                props = {"raw": r["properties_json"]}
            locator = props.get("source_locator") or {}
            label = r["record_type"].replace("_", " ")
            fields = props.get("fields")
            if isinstance(fields, list) and fields:
                first = fields[0]
                value = first.get("value_raw") or first.get("amount_raw") or first.get("value")
                if value is not None:
                    label = f"{first.get('name', label)}: {value}"
            rec = add_node(
                "record",
                r["record_id"],
                label,
                record_type=r["record_type"],
                properties=props,
                quote=locator.get("quote"),
                chunk_id=locator.get("chunk_id"),
            )
            add_edge(rec, nid("experiment", r["experiment_id"]), "describes_experiment")
            add_edge(rec, nid("sample", r["sample_id"]), "describes_sample")
            add_edge(rec, nid("step", r["step_id"]), "describes_step")

    if table_exists(con, "kg_reagent"):
        for r in con.execute("select * from kg_reagent"):
            reagent = add_node(
                "reagent",
                r["reagent_id"],
                r["amount_raw"] or r["reagent_id"],
                amount_raw=r["amount_raw"],
                quantity_json=r["quantity_json"],
            )
            add_edge(reagent, nid("entity", r["entity_id"]), "uses_entity")
            add_edge(reagent, nid("step", r["step_id"]), "added_in_step")
            add_edge(reagent, nid("experiment", r["experiment_id"]), "used_in_experiment")

    if table_exists(con, "kg_condition"):
        for r in con.execute("select * from kg_condition"):
            cond = add_node(
                "condition",
                r["condition_id"],
                f"{r['name']}: {r['value_raw']}",
                name=r["name"],
                value_raw=r["value_raw"],
            )
            add_edge(cond, nid("step", r["step_id"]), "condition_of_step")
            add_edge(cond, nid("experiment", r["experiment_id"]), "condition_of_experiment")

    active_measurements: set[str] | None = None
    if table_exists(con, "measurement_lifecycle"):
        active_measurements = {
            r[0] for r in con.execute("select measurement_id from measurement_lifecycle where active=1")
        }
    if table_exists(con, "measurement"):
        for r in con.execute("select * from measurement"):
            if active_measurements is not None and r["measurement_id"] not in active_measurements:
                continue
            m = add_node(
                "measurement",
                r["measurement_id"],
                f"{r['property_name']}: {r['value_raw']}",
                property_name=r["property_name"],
                value_raw=r["value_raw"],
                value_numeric=r["value_numeric"],
                unit=r["unit_raw"],
                uncertainty=r["uncertainty_raw"],
            )
            add_edge(m, nid("sample", r["sample_id"]), "measured_on")
            add_edge(m, nid("experiment", r["experiment_id"]), "measured_in")

    if table_exists(con, "kg_measurement_comparison"):
        for r in con.execute("select * from kg_measurement_comparison"):
            add_edge(
                nid("measurement", r["template_measurement_id"]),
                nid("measurement", r["product_measurement_id"]),
                "template_to_product",
                comparison_id=r["comparison_id"],
                pairing_basis=r["pairing_basis"],
                evidence_ids=r["evidence_ids"],
            )

    if table_exists(con, "kg_stage_node_v19"):
        for r in con.execute("select * from kg_stage_node_v19"):
            add_node(
                "stage",
                r["stage_id"],
                r["material_label"],
                stage_role=r["stage_role"],
                sample_ref=r["sample_ref"],
                identity_status=r["identity_status"],
                evidence_ids=r["source_evidence_ids"],
            )
    if table_exists(con, "kg_current_stage_relation"):
        for r in con.execute("select * from kg_current_stage_relation"):
            add_edge(
                nid("stage", r["subject_stage"]),
                nid("stage", r["object_stage"]),
                r["predicate"],
                evidence_ids=r["evidence_ids"],
                identity_status=r["identity_status"],
                review_status=r["review_status"],
            )

    if table_exists(con, "kg_etch_optical_observation_v21"):
        for r in con.execute("select * from kg_etch_optical_observation_v21"):
            o = add_node(
                "observation",
                r["observation_id"],
                f"{r['stage_scope']}: {r['value_raw']}",
                stage_scope=r["stage_scope"],
                material=r["subject_label"],
                property_name=r["property_name"],
                value_raw=r["value_raw"],
                statement_kind=r["statement_kind"],
                evidence_id=r["evidence_id"],
            )
            add_edge(o, nid("evidence", r["evidence_id"]), "supported_by")

    if table_exists(con, "kg_figure_batch_stat"):
        for r in con.execute("select * from kg_figure_batch_stat"):
            v = add_node(
                "visual_stat",
                r["record_id"],
                f"{r['figure']} B{r['batch']} {r['category']} {r['percentage']}%",
                figure=r["figure"],
                panel=r["panel"],
                batch=r["batch"],
                category=r["category"],
                percentage=r["percentage"],
                page=r["source_page_printed"],
                sample_identity=r["sample_identity"],
                summary_aggregation=r["summary_aggregation"],
            )
            add_edge(v, nid("evidence", r["evidence_id"]), "read_from_figure")

    evidence_rows: dict[str, sqlite3.Row] = {}
    if table_exists(con, "evidence_span"):
        evidence_rows = {r["evidence_id"]: r for r in con.execute("select * from evidence_span")}
    if table_exists(con, "kg_visual_evidence"):
        for r in con.execute("select * from kg_visual_evidence"):
            add_node(
                "evidence",
                r["visual_evidence_id"],
                f"{r['figure']} panel {r['panel']}",
                evidence_type=r["evidence_type"],
                page=r["source_page_printed"],
                quote=r["quote"],
                status=r["status"],
            )
    if table_exists(con, "kg_support"):
        for r in con.execute("select * from kg_support"):
            record_kind = "record" if r["record_type"] == "typed_record" else r["record_type"]
            source = nid(record_kind, r["record_id"])
            if source not in nodes:
                continue
            ev = evidence_rows.get(r["evidence_id"])
            target = add_node(
                "evidence",
                r["evidence_id"],
                f"Evidence {r['evidence_id']}",
                chunk_id=ev["chunk_id"] if ev else None,
                page_start=ev["page_start"] if ev else None,
                page_end=ev["page_end"] if ev else None,
                quote=ev["quote"] if ev else None,
            )
            add_edge(source, target, "supported_by")

    # Ensure evidence nodes referenced by newer auxiliary tables have their text.
    for ev_id, ev in evidence_rows.items():
        ev_node = nid("evidence", ev_id)
        if ev_node in nodes:
            nodes[ev_node]["details"].update(
                {
                    "chunk_id": ev["chunk_id"],
                    "page_start": ev["page_start"],
                    "page_end": ev["page_end"],
                    "quote": ev["quote"],
                }
            )

    con.close()
    counts: dict[str, int] = {}
    for node in nodes.values():
        counts[node["type"]] = counts.get(node["type"], 0) + 1
    return {
        "database": str(db_path),
        "status": "candidate_graph; local review tool; not expert acceptance",
        "nodes": list(nodes.values()),
        "edges": edges,
        "counts": counts,
        "corpus": corpus,
    }


def normalized_graph_page(db_path: Path, limit: int, offset: int, category: str = "") -> dict:
    """Read one node page and its induced event edges directly from indexed SQL."""
    con = connect_readonly(db_path)
    try:
        meta = json.loads(con.execute("select value from nk_graph_meta where key='summary'").fetchone()[0])
        order = ("case node_type when 'canonical_concept' then 0 when 'fact' then 1 "
                 "when 'experiment' then 2 when 'sample' then 3 when 'step' then 4 "
                 "when 'condition' then 5 when 'measurement' then 6 when 'hypothesis' then 7 else 99 end,id")
        where, params = (("where category_path=? and node_type='canonical_concept'", (category,))
                         if category else ("", ()))
        total = con.execute(f"select count(*) from nk_graph_node {where}", params).fetchone()[0]
        rows = con.execute(f"select * from nk_graph_node {where} order by {order} limit ? offset ?", params + (limit, offset))
        nodes = []
        for row in rows:
            details = json.loads(row["payload"])
            nodes.append({"id": row["id"], "raw_id": details.get("canonical_id") or details.get("source_record_id") or row["id"],
                          "type": row["node_type"], "label": row["label"], "details": details})
        ids = [n["id"] for n in nodes]
        edges = []
        if ids:
            marks = ",".join("?" for _ in ids)
            sql = ("select e.event_id,e.source_record_id,e.field_path,e.field_name,e.raw_value,"
                   "m.source_id,m.target_ids,m.relation,m.mapping_status from nk_relation_endpoint ep "
                   "join nk_relation_event e using(event_id) join nk_relation_mapping m using(event_id) "
                   f"where ep.direction='out' and ep.node_id in ({marks}) and ep.other_id in ({marks}) order by e.event_id")
            for row in con.execute(sql, tuple(ids + ids)):
                target = json.loads(row["target_ids"])[0]
                edges.append({"id": row["event_id"], "source": row["source_id"], "target": target,
                              "relation": row["relation"], "details": {"event_id": row["event_id"],
                              "source_record_id": row["source_record_id"], "field_path": row["field_path"],
                              "field_name": row["field_name"], "raw_value": row["raw_value"],
                              "mapping_status": row["mapping_status"]}})
        norm = json.loads(con.execute("select value from nk_meta where key='summary'").fetchone()[0]).get("stats", {})
        counts = {r[0]: r[1] for r in con.execute("select node_type,count(*) from nk_graph_node group by node_type")}
        corpus = {"paper_count": con.execute("select count(distinct doi) from record").fetchone()[0],
                  "document_count": con.execute("select count(distinct json_extract(payload,'$.document_id')) from record where kind='evidence'").fetchone()[0],
                  "entity_count": con.execute("select count(*) from record where kind='entities'").fetchone()[0],
                  "normalized_concepts": counts.get("canonical_concept", 0),
                  "normalized_mentions": con.execute("select count(*) from nk_identity").fetchone()[0],
                  "fact_count": counts.get("fact", 0), "evidence_ref_count": meta.get("evidence_ref_count", 0),
                  "source_record_count": meta.get("source_records_preserved", 0), "support_count": meta.get("support_rows_preserved", 0)}
        return {"database": str(db_path), "status": "分页局部图；科学未决保持未决", "nodes": nodes, "edges": edges,
                "counts": counts, "academic": {"domain_labels": meta.get("domain_labels", {}),
                "domain_counts": meta.get("domain_counts", {}), "category_counts": meta.get("category_counts", {}),
                "category_labels": meta.get("category_labels", {}), "category_definitions": meta.get("category_definitions", {})},
                "corpus": corpus, "normalization": norm, "projection_meta": meta,
                "projection_audit": {"semantic_acceptance": False, "source_records_preserved": True,
                                     "evidence_nodes_on_canvas": False, "evidence_reference_count": meta.get("evidence_ref_count", 0)},
                "pagination": {"total": total, "offset": offset, "limit": limit, "has_more": offset + limit < total},
                "relation_event_total": meta.get("relation_event_count", 0)}
    finally:
        con.close()


def evidence_refs_from_db(db_path: Path, owner_id: str, limit: int = 50, offset: int = 0,
                          rag_db_path: Path = DEFAULT_RAG_DB) -> dict:
    """Lazy evidence lookup; evidence remains a reference, not a graph node."""
    con = connect_readonly(db_path)
    try:
        if not table_exists(con, "nk_evidence_ref"):
            return {"owner_id": owner_id, "items": [], "total": 0, "limit": limit, "offset": offset}
        total = con.execute(
            "select count(*) from nk_evidence_ref where owner_id=?", (owner_id,)
        ).fetchone()[0]
        rows = con.execute(
            "select r.*,l.source_version,src.payload from nk_evidence_ref r "
            "left join nk_evidence_link l on l.link_id=r.link_id "
            "left join record src on src.id=r.evidence_id "
            "where r.owner_id=? order by r.doi,r.document_id,r.chunk_id,r.start limit ? offset ?",
            (owner_id, limit, offset),
        )
        rag = None
        rag_error = None
        if rag_db_path.exists():
            try:
                rag = connect_readonly(rag_db_path)
                rag.execute("select 1 from chunks limit 1").fetchone()
            except (sqlite3.Error, OSError) as exc:
                if rag:
                    rag.close()
                rag = None
                rag_error = f"RAG database unavailable: {type(exc).__name__}"
        else:
            rag_error = "RAG database file unavailable"
        items = []
        for row in rows:
            payload = json.loads(row["payload"] or "{}")
            try:
                live = rag.execute(
                    "select document_id,text_clean,content_hash from chunks where chunk_id=?", (row["chunk_id"],)
                ).fetchone() if rag and row["chunk_id"] else None
            except sqlite3.Error as exc:
                live = None
                rag_error = f"RAG query unavailable: {type(exc).__name__}"
            start, end, quote = row["start"], row["end"], payload.get("quote")
            span_ok = bool(live and live["document_id"] == row["document_id"] and
                           isinstance(start, int) and isinstance(end, int) and 0 <= start <= end <= len(live["text_clean"]) and
                           live["text_clean"][start:end] == quote)
            rag_state = "rag_current" if span_ok else ("rag_stale" if live else ("rag_unavailable" if rag_error else "historical_snapshot"))
            items.append({
                "link_id": row["link_id"], "source_version": row["source_version"],
                "evidence_id": row["evidence_id"], "doi": row["doi"],
                "document_id": row["document_id"], "chunk_id": row["chunk_id"],
                "page_start": row["page_start"], "page_end": row["page_end"],
                "start": start, "end": end,
                "match_status": row["match_status"], "quote": quote,
                "quote_hash": hashlib.sha256((quote or "").encode("utf-8")).hexdigest(),
                "role": row["role"] if "role" in row.keys() else "evidence",
                "field_path": row["field_path"] if "field_path" in row.keys() else None,
                "evidence_role": "RAG_reference_only",
                "rag_state": rag_state,
                "rag_content_hash": live["content_hash"] if live else None,
                "rag_document_id": live["document_id"] if live else None,
                "rag_text": live["text_clean"][start:end] if span_ok else None,
                "rag_unavailable_reason": rag_error,
                "scientific_judgment_state": "not_available_pending_review",
            })
        if rag:
            rag.close()
        return {"owner_id": owner_id, "items": items, "total": total, "limit": limit, "offset": offset}
    finally:
        con.close()


def relation_events_from_db(db_path: Path, node_id: str, limit: int = 50, offset: int = 0) -> dict:
    """Paged event-level adjacency. Parallel events and self-loops stay distinct."""
    con = connect_readonly(db_path)
    try:
        total = con.execute("select count(distinct event_id) from nk_relation_endpoint where node_id=?", (node_id,)).fetchone()[0]
        rows = con.execute(
            "select distinct e.*,m.source_id,m.target_ids,m.relation,m.mapping_status,m.rule_version "
            "from nk_relation_endpoint ep join nk_relation_mapping m using(event_id) "
            "join nk_relation_event e using(event_id) where ep.node_id=? order by e.event_id limit ? offset ?",
            (node_id, limit, offset)
        )
        items = [{**dict(r), "target_ids": json.loads(r["target_ids"]),
                  "original_target_ids": json.loads(r["original_target_ids"])} for r in rows]
        endpoint_ids = {item["source_id"] for item in items}
        endpoint_ids.update(target for item in items for target in item["target_ids"])
        endpoint_nodes = []
        if endpoint_ids:
            marks = ",".join("?" for _ in endpoint_ids)
            for row in con.execute(f"select * from nk_graph_node where id in ({marks})", tuple(sorted(endpoint_ids))):
                endpoint_nodes.append({"id": row["id"], "raw_id": row["id"], "type": row["node_type"],
                                       "label": row["label"], "details": json.loads(row["payload"])})
        return {"node_id": node_id, "total": total, "limit": limit, "offset": offset,
                "items": items, "endpoint_nodes": endpoint_nodes,
                "has_more": offset + limit < total}
    finally:
        con.close()


class Handler(BaseHTTPRequestHandler):
    server_version = "NanoKGViewer/1.0"

    def send_json(self, payload: dict, status: int = 200) -> None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        try:
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionAbortedError, ConnectionResetError):
            # Large graph responses may be cancelled when the user changes
            # view.  A cancelled browser connection is not a server failure.
            self.close_connection = True

    def do_GET(self) -> None:
        if not self.local_request():
            self.send_json({'error': '仅允许本机访问'}, 403)
            return
        parsed = urlparse(self.path)
        if parsed.path == '/api/session':
            self.send_json({'token': self.server.upload_token})
            return
        if parsed.path == '/api/jobs':
            self.send_json({'jobs': self.server.jobs.list_jobs()})
            return
        if parsed.path == '/api/backend-status':
            self.send_json(self.server.jobs.readiness())
            return
        if parsed.path.startswith('/api/jobs/') and parsed.path.endswith('/graph'):
            try:
                self.send_json(self.server.jobs.get_graph(parsed.path.split('/')[3]))
            except (KeyError, ValueError):
                self.send_json({'error': '此任务尚无可查看的候选图谱'}, 404)
            return
        if parsed.path == "/api/full-graph":
            try:
                self.send_json(graph_from_db(self.server.db_path))  # type: ignore[attr-defined]
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)
            return
        if parsed.path == "/api/graph":
            try:
                query = parse_qs(parsed.query)
                limit = max(1, min(1000, int(query.get("limit", ["200"])[0])))
                offset = max(0, int(query.get("offset", ["0"])[0]))
                category = query.get("category", [""])[0]
                payload = normalized_graph_page(self.server.db_path, limit, offset, category)  # type: ignore[attr-defined]
                self.send_json(payload)
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)
            return
        if parsed.path == "/api/search":
            try:
                query = parse_qs(parsed.query); q = query.get("q", [""])[0].strip()
                limit = max(1, min(100, int(query.get("limit", ["20"])[0])))
                offset = max(0, int(query.get("offset", ["0"])[0]))
                con = connect_readonly(self.server.db_path)  # type: ignore[attr-defined]
                pattern = f"%{q}%"
                total = con.execute("select count(*) from nk_graph_node where label like ? or id like ?", (pattern, pattern)).fetchone()[0]
                rows = con.execute("select id,node_type,label,domain,category_path,payload from nk_graph_node "
                                   "where label like ? or id like ? order by label limit ? offset ?",
                                   (pattern, pattern, limit, offset))
                items = [{"id": r["id"], "type": r["node_type"], "label": r["label"],
                          "domain": r["domain"], "category_path": r["category_path"],
                          "details": json.loads(r["payload"])} for r in rows]
                con.close(); self.send_json({"q": q, "items": items, "total": total, "limit": limit, "offset": offset})
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)
            return
        if parsed.path == "/api/evidence":
            try:
                query = parse_qs(parsed.query)
                owner_id = query.get("owner_id", [""])[0]
                if not owner_id:
                    self.send_json({"error": "缺少 owner_id"}, 400)
                    return
                limit = max(1, min(200, int(query.get("limit", ["50"])[0])))
                offset = max(0, int(query.get("offset", ["0"])[0]))
                self.send_json(evidence_refs_from_db(self.server.db_path, owner_id, limit, offset,
                                                     self.server.rag_db_path))  # type: ignore[attr-defined]
            except ValueError:
                self.send_json({"error": "分页参数无效"}, 400)
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)
            return
        if parsed.path == "/api/relations":
            try:
                query = parse_qs(parsed.query)
                node_id = query.get("node_id", [""])[0]
                if not node_id:
                    self.send_json({"error": "缺少 node_id"}, 400); return
                limit = max(1, min(200, int(query.get("limit", ["50"])[0])))
                offset = max(0, int(query.get("offset", ["0"])[0]))
                self.send_json(relation_events_from_db(self.server.db_path, node_id, limit, offset))  # type: ignore[attr-defined]
            except ValueError:
                self.send_json({"error": "分页参数无效"}, 400)
            except Exception as exc:
                self.send_json({"error": str(exc)}, 500)
            return
        if parsed.path == "/api/health":
            refresh = self.server.snapshot_refresher.status()  # type: ignore[attr-defined]
            self.send_json({"ok": True, "database": str(self.server.db_path),
                            "snapshot_refresh": refresh})  # type: ignore[attr-defined]
            return

        relative = parsed.path.lstrip("/") or "entity_explorer.html"
        target = (STATIC_DIR / relative).resolve()
        if STATIC_DIR.resolve() not in target.parents and target != STATIC_DIR.resolve():
            self.send_error(403)
            return
        if not target.exists() or not target.is_file():
            self.send_error(404)
            return
        data = target.read_bytes()
        self.send_response(200)
        self.send_header("Content-Type", mimetypes.guess_type(target.name)[0] or "application/octet-stream")
        self.send_header("Content-Length", str(len(data)))
        if target.name in {"entity_explorer.html", "entity_projection.js"}:
            # These files are atomically replaced after a projection update;
            # reusing an old 50+ MB browser cache would hide newly added entities.
            self.send_header("Cache-Control", "no-store, max-age=0")
        else:
            self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)

    def local_request(self):
        expected = {f'127.0.0.1:{self.server.server_port}', f'localhost:{self.server.server_port}'}
        if self.headers.get('Host') not in expected:
            return False
        origin = self.headers.get('Origin')
        return not origin or origin in {'http://' + host for host in expected}

    def do_POST(self):
        if not self.local_request() or not secrets.compare_digest(
            self.headers.get('X-Upload-Token', ''), self.server.upload_token
        ):
            self.send_json({'error': '请从本机导入页面操作'}, 403)
            return
        route = urlparse(self.path).path
        try:
            if route == '/api/graph-read':
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 64 * 1024:
                    self.send_json({'error': '读图请求大小不正确'}, 413)
                    return
                payload = json.loads(self.rfile.read(length).decode('utf-8'))
                question = str(payload.get('question') or '').strip()
                if not question or len(question) > 5000:
                    raise ValueError('问题不能为空且不能超过 5000 字符')
                response = post_rag_json('/api/graph-context', {
                    'question': question, 'doi': str(payload.get('doi') or '').strip(),
                    'max_hops': 2, 'top_k': min(max(int(payload.get('top_k', 8)), 1), 20),
                }, 60)
                response.update(reader_only=True, model_called=False,
                    translation_note='本诊断不调用翻译模型；中文未命中不代表无证据。完整检索继续复用 RAG 双语规划。')
                self.send_json(response)
            elif route == '/api/ask':
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 64 * 1024:
                    self.send_json({'error': '问题请求大小不正确'}, 413)
                    return
                payload = json.loads(self.rfile.read(length).decode('utf-8'))
                question = str(payload.get('question', '')).strip()
                if not question or len(question) > 5000:
                    raise ValueError('问题不能为空且不能超过 5000 字符')
                workflow = str(payload.get('workflow', 'parallel'))
                if workflow not in {'parallel', 'serial'}:
                    raise ValueError('workflow 只能是 parallel 或 serial')
                doi = str(payload.get('doi', '')).strip()
                profile = str(payload.get('profile', 'fast'))
                if profile not in {'fast', 'deep', 'expert'}:
                    raise ValueError('未知回答模式')
                top_k = min(max(int(payload.get('top_k', 8)), 3), 20)
                answer_payload = {
                    'question': question, 'doi': doi, 'profile': profile,
                    'top_k': top_k, 'graph_enhanced': workflow == 'serial',
                }
                if workflow == 'parallel':
                    # Two independent branches: the answer is produced by the
                    # baseline RAG, while the graph returns an auditable path.
                    # Neither branch silently overwrites the other.
                    graph_payload = {
                        'question': question, 'doi': doi, 'top_k': top_k,
                    }
                    with ThreadPoolExecutor(max_workers=2) as pool:
                        answer_future = pool.submit(post_rag_json, '/api/answer', answer_payload)
                        graph_future = pool.submit(post_rag_json, '/api/graph-preview', graph_payload, 300)
                        try:
                            answer_response = answer_future.result()
                        except Exception as exc:
                            answer_response = {'answer': {'released': False,
                                'output_status': 'execution_failed',
                                'text': 'RAG 回答分支失败：' + str(exc)}}
                        try:
                            graph_response = graph_future.result()
                        except Exception as exc:
                            graph_response = {'graph_context': {'status': 'fallback',
                                'reason': type(exc).__name__,
                                'message': '图谱分支失败，独立 RAG 结果保留：' + str(exc)}, 'results': []}
                    graph_context = graph_response.get('graph_context') or {}
                    graph_results = graph_response.get('results') or []
                else:
                    # Serial branch: graph candidates are merged before the
                    # established audit, generation and claim verification.
                    answer_response = post_rag_json('/api/answer', answer_payload)
                    graph_context = answer_response.get('graph_context') or {}
                    graph_results = []
                answer = answer_response.get('answer') or {}
                self.send_json({
                    'workflow': workflow,
                    'answer': answer.get('text', ''),
                    'released': bool(answer.get('released')),
                    'output_status': answer.get('output_status'),
                    'answerability': answer.get('answerability'),
                    'citations': answer.get('citation_ids') or [],
                    'evidence': answer_response.get('evidence') or [],
                    'graph_context': graph_context,
                    'graph_results': graph_results,
                    'history_id': answer_response.get('history_id'),
                    'verification': answer.get('post_verification') or {},
                    'correctness': answer.get('correctness_review') or {},
                })
            elif route == '/api/upload':
                length = int(self.headers.get('Content-Length', '0'))
                if not 0 < length <= 50 * 1024 * 1024:
                    self.send_json({'error': 'PDF 大小必须为 1 字节至 50 MB'}, 413)
                    return
                if self.headers.get('Content-Type', '').split(';')[0] != 'application/pdf':
                    self.send_json({'error': '请上传 PDF'}, 415)
                    return
                body = self.rfile.read(length)
                if len(body) != length:
                    raise ValueError('上传未完成')
                job = self.server.jobs.submit_pdf(unquote(self.headers.get('X-Filename', 'document.pdf')), body)
                self.send_json(job, 202)
            elif route.startswith('/api/jobs/') and route.endswith('/retry'):
                job_id = route.split('/')[3]
                self.send_json(self.server.jobs.retry(job_id), 202)
            else:
                self.send_json({'error': '未知操作'}, 404)
        except (ValueError, KeyError) as exc:
            self.send_json({'error': str(exc)}, 400)
        except (ConnectionError, TimeoutError) as exc:
            self.send_json({'error': str(exc)}, 503)
        except Exception as exc:
            if route == '/api/ask':
                self.send_json({'error': f'协同问答失败：{type(exc).__name__}'}, 500)
            else:
                self.send_json({'error': '导入失败，请检查本地任务日志'}, 500)

    def log_message(self, fmt: str, *args) -> None:
        print(f"[viewer] {self.address_string()} - {fmt % args}")


def main() -> None:
    parser = argparse.ArgumentParser(description="纳米文献知识图谱本地查看器")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--port", type=int, default=8877)
    parser.add_argument("--no-browser", action="store_true")
    parser.add_argument("--rag-db", type=Path, default=DEFAULT_RAG_DB)
    parser.add_argument('--jobs-dir', type=Path, default=APP_DIR / 'data/ingestion')
    args = parser.parse_args()
    if not args.db.exists():
        raise SystemExit(f"数据库不存在：{args.db}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    server.db_path = args.db.resolve()  # type: ignore[attr-defined]
    server.rag_db_path = args.rag_db.resolve()  # type: ignore[attr-defined]
    from ingestion import JobStore
    server.jobs = JobStore(args.jobs_dir)
    server.snapshot_refresher = SnapshotRefresher(server.db_path)  # type: ignore[attr-defined]
    server.upload_token = secrets.token_urlsafe(32)
    url = f"http://127.0.0.1:{args.port}/"
    print(f"纳米知识图谱查看器：{url}")
    print(f"只读数据库：{server.db_path}")
    print("关闭此窗口即可停止服务。")
    if not args.no_browser:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        server.jobs.close()
        server.snapshot_refresher.close()  # type: ignore[attr-defined]


if __name__ == "__main__":
    main()

