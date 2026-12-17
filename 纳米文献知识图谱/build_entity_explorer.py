"""Export a full-corpus, read-only entity explorer dataset.

This exporter never infers relations from names, co-occurrence, or shared
experiments.  It only follows DOI-scoped explicit references already present
in the source payload and the published event/evidence ledgers.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sqlite3
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from build_graph_projection import CATEGORY_COMPAT
from graph_snapshot import source_manifest


APP_DIR = Path(__file__).resolve().parent
DEFAULT_DB = APP_DIR / "data" / "current_candidate.sqlite"
DEFAULT_OUTPUT = APP_DIR / "data" / "entity_explorer.json"
DEFAULT_AUDIT = APP_DIR / "data" / "entity_explorer_audit.json"
DEFAULT_RAG = APP_DIR.parent / "Scientific_PDF_Cleaner_v2.1.3_Source" / "data" / "retrieval" / "scientific_rag.sqlite"
TAXONOMY = APP_DIR / "model_config" / "taxonomy_v3.json"
ALLOWED_TARGET_PATHS = {"$.object.entity_ref", "$.object.material_ref", "$.object_ref"}


def jload(value: str | None, default=None):
    try:
        return json.loads(value) if value is not None else default
    except json.JSONDecodeError:
        return default


def stable_id(prefix: str, *parts: object) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{prefix}:{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:24]}"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def readonly(path: Path) -> sqlite3.Connection:
    con = sqlite3.connect(f"file:{path.resolve().as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def atomic_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser(description="导出全库实体浏览与显式关系原型")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--audit", type=Path, default=DEFAULT_AUDIT)
    parser.add_argument("--rag-db", type=Path, default=DEFAULT_RAG)
    args = parser.parse_args()

    before_hash = file_sha256(args.db)
    taxonomy = jload(TAXONOMY.read_text(encoding="utf-8"), {})
    taxonomy_ids = {item["id"] for item in taxonomy.get("categories", [])}
    con = readonly(args.db)
    con.execute('BEGIN')
    manifest = source_manifest(con)
    record_rows = list(con.execute("select id,doi,kind,local_id,payload from record order by id"))
    records = {
        row["id"]: {"id": row["id"], "doi": row["doi"], "kind": row["kind"],
                    "local_id": row["local_id"], "data": jload(row["payload"], {})}
        for row in record_rows
    }
    normalized_quantities = {row["record_id"]: jload(row["payload"], {})
                             for row in con.execute("select record_id,payload from nk_quantity")}
    normalized_claims = {row["record_id"]: jload(row["payload"], {})
                         for row in con.execute("select record_id,payload from nk_claim")}
    for record_id, normalized in normalized_quantities.items():
        if record_id in records:
            records[record_id]["normalized_quantity"] = normalized
    for record_id, normalized in normalized_claims.items():
        if record_id in records:
            records[record_id]["normalized_claim"] = normalized
    local: dict[tuple[str, str], list[str]] = defaultdict(list)
    for record in records.values():
        local[(record["doi"], record["local_id"])].append(record["id"])

    identities = dict(con.execute("select record_id,canonical_id from nk_identity"))
    concept_payloads = {row["id"]: jload(row["payload"], {}) for row in con.execute("select id,payload from nk_concept order by id")}
    entity_record_ids = {rid for rid, record in records.items() if record["kind"] == "entities"}
    sample_record_ids = {rid for rid, record in records.items() if record["kind"] == "samples"}
    experiment_record_ids = {rid for rid, record in records.items() if record["kind"] == "experiments"}

    event_rows = []
    events_by_source: dict[str, list[dict]] = defaultdict(list)
    for row in con.execute(
        "select e.*,m.source_id,m.target_ids,m.relation,m.mapping_status,m.rule_version "
        "from nk_relation_event e join nk_relation_mapping m using(event_id) order by e.event_id"
    ):
        event = {
            "event_id": row["event_id"], "source_record_id": row["source_record_id"],
            "source_kind": row["source_kind"], "field_path": row["field_path"],
            "field_name": row["field_name"], "raw_value": row["raw_value"],
            "original_source_id": row["original_source_id"],
            "original_target_ids": jload(row["original_target_ids"], []),
            "source_id": row["source_id"], "target_ids": jload(row["target_ids"], []),
            "mapping_status": row["mapping_status"], "relation": row["relation"],
            "source_version": row["source_version"], "rule_version": row["rule_version"],
        }
        event_rows.append(event)
        events_by_source[event["source_record_id"]].append(event)

    def one_doi_target(doi: str, local_id: object, kinds: set[str]) -> str | None:
        if not isinstance(local_id, str):
            return None
        candidates = [rid for rid in local.get((doi, local_id), []) if records[rid]["kind"] in kinds]
        return candidates[0] if len(candidates) == 1 else None

    def canonical_for_entity_record(record_id: str | None) -> str | None:
        return identities.get(record_id) if record_id in entity_record_ids else None

    sample_to_concept: dict[str, str] = {}
    for sample_id in sample_record_ids:
        sample = records[sample_id]
        entity_id = one_doi_target(sample["doi"], sample["data"].get("material_ref"), {"entities"})
        canonical_id = canonical_for_entity_record(entity_id)
        if canonical_id:
            sample_to_concept[sample_id] = canonical_id

    entity_data = {}
    for canonical_id, payload in concept_payloads.items():
        entity_data[canonical_id] = {
            "id": canonical_id, "name": payload.get("name") or canonical_id,
            "category_original": payload.get("category") or "unclassified",
            "category": CATEGORY_COMPAT.get(payload.get("category") or "unclassified",
                                            payload.get("category") or "unclassified"),
            "aliases": sorted({str(x) for x in payload.get("aliases", []) if x}),
            "members": [], "samples": [], "observations": [], "claims": [], "uses": [],
        }
    for record_id, canonical_id in identities.items():
        if canonical_id not in entity_data:
            raise RuntimeError(f"identity points outside concept registry: {record_id} -> {canonical_id}")
        entity_data[canonical_id]["members"].append(record_id)
    for sample_id, canonical_id in sample_to_concept.items():
        entity_data[canonical_id]["samples"].append(sample_id)

    # Associate records only through explicit entity/sample/material reference events.
    association_paths: dict[tuple[str, str], set[str]] = defaultdict(set)
    for event in event_rows:
        source_id = event["source_record_id"]
        for original_target in event["original_target_ids"]:
            canonical_id = canonical_for_entity_record(original_target)
            if not canonical_id and original_target in sample_to_concept:
                canonical_id = sample_to_concept[original_target]
            if canonical_id:
                association_paths[(canonical_id, source_id)].add(event["field_path"])

    for (canonical_id, record_id), paths in association_paths.items():
        kind = records[record_id]["kind"]
        bucket = "observations" if kind == "measurements" else "claims" if kind == "claims" else "samples" if kind == "samples" else "uses"
        if record_id not in entity_data[canonical_id][bucket]:
            entity_data[canonical_id][bucket].append(record_id)
        entity_data[canonical_id].setdefault("link_reasons", {})[record_id] = sorted(paths)

    experiment_context: dict[str, set[str]] = {rid: {rid} for rid in experiment_record_ids}
    for event in event_rows:
        if event["field_name"] != "experiment_ref":
            continue
        for target in event["original_target_ids"]:
            if target in experiment_record_ids:
                experiment_context.setdefault(target, {target}).add(event["source_record_id"])

    edges = []
    review = []
    claim_ids = sorted(rid for rid, record in records.items() if record["kind"] == "claims")
    for claim_id in claim_ids:
        claim = records[claim_id]
        payload = claim["data"]
        claim_events = events_by_source.get(claim_id, [])
        subject_event = next((e for e in claim_events if e["field_path"] == "$.subject_ref"), None)
        source_canonical = None
        source_sample_id = None
        source_reason = None
        if subject_event and len(subject_event["original_target_ids"]) == 1:
            subject_record_id = subject_event["original_target_ids"][0]
            source_canonical = canonical_for_entity_record(subject_record_id)
            if not source_canonical and subject_record_id in sample_to_concept:
                source_canonical = sample_to_concept[subject_record_id]
                source_sample_id = subject_record_id
        if not subject_event:
            source_reason = "missing_explicit_subject_ref_event"
        elif not source_canonical:
            source_reason = "subject_not_unique_entity_or_material_mapped_sample"

        target_events = [
            e for e in claim_events
            if e["field_path"] in ALLOWED_TARGET_PATHS
            and len(e["original_target_ids"]) == 1
            and e["original_target_ids"][0] in entity_record_ids
        ]
        targets = []
        for target_event in target_events:
            target_record_id = target_event["original_target_ids"][0]
            target_canonical = canonical_for_entity_record(target_record_id)
            if target_canonical:
                targets.append((target_canonical, target_event))
        # Preserve scope as DOI-qualified global record IDs; never use it to infer an endpoint.
        experiment_id = one_doi_target(claim["doi"], payload.get("experiment_ref"), {"experiments"})
        sample_id = one_doi_target(claim["doi"], payload.get("sample_ref"), {"samples"}) or source_sample_id
        scope_paths = [e["field_path"] for e in claim_events if e["field_name"] in {"experiment_ref", "sample_ref"}]

        if source_reason or not targets:
            review.append({
                "claim_id": claim_id, "doi": claim["doi"],
                "reason": source_reason or "no_allowed_explicit_primary_entity_object",
                "details": {"subject_ref": payload.get("subject_ref"),
                            "allowed_target_paths": sorted(ALLOWED_TARGET_PATHS),
                            "observed_reference_paths": sorted(e["field_path"] for e in claim_events)},
            })
            continue
        for ordinal, (target_canonical, target_event) in enumerate(targets):
            endpoint_events = [subject_event, target_event]
            source_event_ids = [e["event_id"] for e in claim_events]
            edges.append({
                "id": stable_id("entity-edge", claim_id, target_event["event_id"], ordinal),
                "source": source_canonical, "target": target_canonical,
                "predicate": payload.get("predicate"), "claim_id": claim_id, "doi": claim["doi"],
                "experiment_id": experiment_id, "sample_id": sample_id,
                "scope_path": sorted(set(scope_paths)),
                "source_event_ids": source_event_ids,
                "source_field_paths": sorted({e["field_path"] for e in claim_events}),
                "endpoint_event_ids": [e["event_id"] for e in endpoint_events if e],
                "endpoint_field_paths": [e["field_path"] for e in endpoint_events if e],
                "status": "source_claim_explicit_endpoints; scientific_interpretation_not_upgraded",
            })

    rag = None
    rag_error = None
    if args.rag_db.exists():
        try:
            rag = readonly(args.rag_db)
            rag.execute("select 1 from chunks limit 1").fetchone()
        except (sqlite3.Error, OSError) as exc:
            if rag:
                rag.close()
            rag = None
            rag_error = f"{type(exc).__name__}: {exc}"
    else:
        rag_error = "RAG database file unavailable"

    evidence_links = []
    rag_states = Counter()
    rag_checked_at = datetime.now(timezone.utc).isoformat()
    for evidence_id, evidence_record in records.items():
        if evidence_record["kind"] != "evidence":
            continue
        snapshot = evidence_record["data"]
        quote = snapshot.get("quote")
        live = None
        if rag and snapshot.get("chunk_id"):
            try:
                live = rag.execute(
                    "select document_id,text_clean,content_hash from chunks where chunk_id=?", (snapshot.get("chunk_id"),)
                ).fetchone()
            except sqlite3.Error as exc:
                rag_error = f"{type(exc).__name__}: {exc}"
        start, end = snapshot.get("start"), snapshot.get("end")
        matched = bool(
            live and live["document_id"] == snapshot.get("document_id")
            and isinstance(start, int) and isinstance(end, int)
            and 0 <= start <= end <= len(live["text_clean"])
            and live["text_clean"][start:end] == quote
        )
        state = "rag_current" if matched else "rag_stale" if live else "rag_unavailable" if rag_error else "historical_snapshot"
        rag_states[state] += 1
        evidence_record["rag"] = {
            "state": state, "checked_at": rag_checked_at,
            "quote_hash": hashlib.sha256((quote or "").encode("utf-8")).hexdigest(),
            "rag_content_hash": live["content_hash"] if live else None,
            "rag_document_id": live["document_id"] if live else None,
            "unavailable_reason": rag_error if state == "rag_unavailable" else None,
            "policy": "build_time_read_only_span_check; not live retrieval at click time",
        }
    evidence_query = (
        "select l.*,r.doi,r.document_id,r.chunk_id,r.page_start,r.page_end,r.start,r.end,r.match_status "
        "from nk_evidence_link l join nk_evidence_ref r using(link_id) order by l.link_id"
    )
    for row in con.execute(evidence_query):
        evidence_links.append({
            "link_id": row["link_id"], "owner_record_id": row["owner_record_id"],
            "owner_id": row["owner_id"], "evidence_id": row["evidence_id"],
            "role": row["role"], "field_path": row["field_path"], "field_name": row["field_name"],
            "source_version": row["source_version"], "doi": row["doi"],
            "document_id": row["document_id"], "chunk_id": row["chunk_id"],
            "page_start": row["page_start"], "page_end": row["page_end"],
            "start": row["start"], "end": row["end"], "match_status": row["match_status"],
        })
    if rag:
        rag.close()

    for entity in entity_data.values():
        for key in ("members", "samples", "observations", "claims", "uses"):
            entity[key] = sorted(set(entity[key]))
        entity["counts"] = {key: len(entity[key]) for key in ("members", "samples", "observations", "claims", "uses")}
    entities = sorted(entity_data.values(), key=lambda item: item["id"])
    assigned_observations = {rid for entity in entities for rid in entity["observations"]}
    assigned_claims = {rid for entity in entities for rid in entity["claims"]}
    reviewed_claims = {item["claim_id"] for item in review}
    edged_claims = {edge["claim_id"] for edge in edges}
    unassigned_records = []
    for record_id, record in sorted(records.items()):
        if record["kind"] == "measurements" and record_id not in assigned_observations:
            unassigned_records.append({"record_id": record_id, "kind": "measurements",
                                       "reason": "no_explicit_entity_or_material_mapped_sample_reference"})
        elif record["kind"] == "claims" and record_id not in assigned_claims | reviewed_claims | edged_claims:
            unassigned_records.append({"record_id": record_id, "kind": "claims",
                                       "reason": "not_assigned_to_entity_edge_or_review"})
    experiment_context_json = {key: sorted(value) for key, value in sorted(experiment_context.items())}
    graph_meta_row = con.execute("select value from nk_graph_meta where key='summary'").fetchone()
    graph_meta = jload(graph_meta_row[0], {}) if graph_meta_row else {}
    counts = {
        "records": len(records), "record_kinds": dict(Counter(r["kind"] for r in records.values())),
        "entities": len(entities), "identity_members": sum(len(e["members"]) for e in entities),
        "samples_mapped_to_entity": len(sample_to_concept), "entity_edges": len(edges),
        "claims_total": len(claim_ids), "claims_with_edges": len({e["claim_id"] for e in edges}),
        "claims_review": len(review), "relation_events": len(event_rows),
        "evidence_links": len(evidence_links), "rag_states": dict(rag_states),
        "experiment_contexts": len(experiment_context_json),
        "normalized_quantities": len(normalized_quantities), "normalized_claims": len(normalized_claims),
        "unassigned_records": len(unassigned_records),
        "unassigned_record_kinds": dict(Counter(item["kind"] for item in unassigned_records)),
    }
    payload = {
        "meta": {
            "schema_version": "entity-explorer-v1.0", "generated_at": datetime.now(timezone.utc).isoformat(),
            "source_db": str(args.db.resolve()), "source_database_sha256": before_hash,
            "source_table_manifest_v1": manifest,
            "source_fingerprint": graph_meta.get("input_fingerprint"),
            "taxonomy": taxonomy,
            "rag": {"database": str(args.rag_db.resolve()), "available": rag_error is None, "error": rag_error},
            "counts": counts,
            "policies": {
                "identity": "published nk_concept/nk_identity only; no name-based merge",
                "association": "DOI-scoped explicit entity/sample/material references only",
                "edges": "source claims with explicit subject and allowed primary object fields only",
                "experiments": "shared context indexed separately; never treated as an entity edge",
                "ledger": "entity edges are a derived subset and do not replace the 10,504 source relation events",
            },
        },
        "entities": entities, "edges": edges, "records": records,
        "relation_events": event_rows, "evidence_links": evidence_links,
        "experiment_context": experiment_context_json, "review": review,
        "unassigned_records": unassigned_records,
    }

    claim_coverage = {e["claim_id"] for e in edges} | {item["claim_id"] for item in review}
    assertions = {
        "all_registered_concepts_once": len(entities) == len(concept_payloads) == 1216 and len({e["id"] for e in entities}) == 1216,
        "all_entity_categories_in_taxonomy": all(e["category"] in taxonomy_ids for e in entities),
        "all_identity_mentions_once": sum(len(e["members"]) for e in entities) == len(identities) == 1512,
        "all_records_preserved": len(records) == 12121,
        "all_claims_accounted": claim_coverage == set(claim_ids),
        "edge_endpoints_registered": all(e["source"] in entity_data and e["target"] in entity_data for e in edges),
        "edge_paths_allowed": all(set(e["endpoint_field_paths"]) <= ({"$.subject_ref"} | ALLOWED_TARGET_PATHS) for e in edges),
        "associations_reference_records": all(rid in records for e in entities for key in ("members", "samples", "observations", "claims", "uses") for rid in e[key]),
        "relation_ledger_complete": len(event_rows) == 10504 and len({e["event_id"] for e in event_rows}) == 10504,
        "evidence_ledger_complete": len(evidence_links) == 12811 and len({e["link_id"] for e in evidence_links}) == 12811,
        "normalized_quantity_complete": len(normalized_quantities) == 2418,
        "normalized_claim_complete": len(normalized_claims) == len(claim_ids) == 1173,
        "measurements_accounted": {rid for rid, r in records.items() if r["kind"] == "measurements"}
            == assigned_observations | {item["record_id"] for item in unassigned_records if item["kind"] == "measurements"},
        "claims_have_destination": set(claim_ids)
            == assigned_claims | reviewed_claims | edged_claims
               | {item["record_id"] for item in unassigned_records if item["kind"] == "claims"},
    }
    if not all(assertions.values()):
        raise RuntimeError(json.dumps(assertions, ensure_ascii=False, sort_keys=True))

    atomic_json(args.output, payload)
    con.close()
    after_hash = file_sha256(args.db)
    audit = {
        "schema_version": "entity-explorer-audit-v1.0", "generated_at": datetime.now(timezone.utc).isoformat(),
        "source_database": str(args.db.resolve()), "source_database_sha256_before": before_hash,
        "source_database_sha256_after": after_hash, "source_database_unchanged": before_hash == after_hash,
        "output": str(args.output.resolve()), "output_sha256": file_sha256(args.output),
        "counts": counts, "assertions": assertions,
        "quality": {
            "category_original_remapped": sum(e["category_original"] != e["category"] for e in entities),
            "category_counts": dict(Counter(e["category"] for e in entities)),
            "edge_predicates": dict(Counter(str(e["predicate"]) for e in edges)),
            "edge_primary_target_paths": dict(Counter(
                next(path for path in e["endpoint_field_paths"] if path != "$.subject_ref") for e in edges)),
            "edges_with_nonendpoint_comparison_control_or_surface_qualifiers": sum(
                any(any(token in path.casefold() for token in ("comparison", "control", "surface", "relative", "different"))
                    and path not in e["endpoint_field_paths"] for path in e["source_field_paths"])
                for e in edges),
            "claims_with_multiple_allowed_object_paths_preserved": sum(
                len({event["field_path"] for event in events_by_source[claim_id]
                     if event["field_path"] in ALLOWED_TARGET_PATHS}) > 1 for claim_id in claim_ids),
            "shared_claim_edge_groups": dict(Counter(e["claim_id"] for e in edges if sum(x["claim_id"] == e["claim_id"] for x in edges) > 1)),
            "review_reasons": dict(Counter(item["reason"] for item in review)),
            "edge_scope_missing_experiment": sum(e["experiment_id"] is None for e in edges),
            "edge_scope_missing_sample": sum(e["sample_id"] is None for e in edges),
            "entities_without_members": sum(not e["members"] for e in entities),
            "entities_with_cross_doi_members": sum(len({records[r]["doi"] for r in e["members"]}) > 1 for e in entities),
        },
    }
    if before_hash != after_hash:
        raise RuntimeError("source database changed during read-only export")
    atomic_json(args.audit, audit)
    print(json.dumps(audit, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

