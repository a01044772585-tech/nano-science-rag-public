"""Build the fast, normalized graph projection consumed by the local viewer.

The source ``record`` / ``support`` tables and the ``nk_*`` normalization
tables are immutable inputs.  This script only replaces derived
``nk_graph_*`` and ``nk_evidence_ref`` tables.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sqlite3
import unicodedata
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path


APP_DIR = Path(__file__).resolve().parent
DEFAULT_DB = APP_DIR / "data" / "current_candidate.sqlite"
TAXONOMY = APP_DIR / "model_config" / "taxonomy_v3.json"

DOMAIN_LABELS = {
    "material": "材料体系",
    "chemical": "化学物种",
    "structure": "结构与形貌",
    "process": "合成与处理",
    "characterization": "表征方法",
    "quantity_property": "物性与实验量",
    "mechanism": "机制与解释",
    "computation": "计算与优化",
    "biology": "生物系统",
    "resource": "设备与数字资源",
    "unclassified": "待分类",
}

# v3.1 was produced with compact category names.  This compatibility map
# changes navigation labels only; it never changes entity identity.
CATEGORY_COMPAT = {
    "material/metal": "material/metal_or_alloy",
    "material/oxide_chalcogenide": "material/oxide_or_chalcogenide",
    "material/carbon": "material/carbon_material",
    "material/mof_cof": "material/mof_or_cof",
    "material/polymer": "material/polymer_or_soft_matter",
    "material/general": "material/unclassified_pending",
    "chemical/amino_acid": "chemical/biomolecule",
    "chemical/peptide": "chemical/biomolecule",
    "chemical/inorganic": "chemical/inorganic_compound",
    "chemical/organic": "chemical/organic_molecule",
    "chemical/polymer": "chemical/polymer_species",
    "chemical/mixture": "chemical/mixture_or_formulation",
    "chemical/general": "chemical/unclassified_pending",
    "structure/crystal": "structure/crystal_phase_or_facet",
    "structure/surface": "structure/surface_or_interface",
    "structure/chirality": "structure/geometric_chirality",
    "structure/general": "structure/unclassified_pending",
    "process/growth": "process/nucleation_or_growth",
    "process/purification": "process/purification_or_separation",
    "process/surface_treatment": "process/ligand_exchange_or_surface_modification",
    "process/general": "process/unclassified_pending",
    "characterization/diffraction": "characterization/diffraction_or_scattering",
    "characterization/chiroptical": "characterization/chiroptical_spectroscopy",
    "characterization/chemical_analysis": "characterization/composition_analysis",
    "characterization/general": "characterization/unclassified_pending",
    "quantity_property/geometry": "quantity_property/geometric_dimension",
    "quantity_property/performance": "quantity_property/performance_metric",
    "quantity_property/general": "quantity_property/unclassified_pending",
    "quantity_property/condition": "quantity_property/unclassified_pending",
    "mechanism/general": "mechanism/unclassified_pending",
    "computation/simulation": "computation/physical_simulation",
    "computation/statistical": "computation/statistics",
    "computation/optimization": "computation/optimization_or_active_learning",
    "computation/automation": "computation/automation_control",
    "computation/general": "computation/unclassified_pending",
    "biology/organism": "biology/animal_or_disease_model",
    "biology/general": "biology/unclassified_pending",
    "resource/automation": "resource/automation_platform",
    "resource/general": "resource/unclassified_pending",
}

REF_KIND = {
    "experiment_ref": "experiments",
    "sample_ref": "samples",
    "step_ref": "steps",
    "material_ref": "entities",
    "entity_ref": "entities",
    "method_ref": "entities",
    "product_sample_ref": "samples",
}

REF_LABEL = {
    "experiment_ref": "实验范围",
    "sample_ref": "样品范围",
    "step_ref": "步骤范围",
    "material_ref": "材料概念",
    "entity_ref": "使用实体",
    "method_ref": "表征方法",
    "product_sample_ref": "产生样品",
    "reagent_refs": "使用试剂",
    "subject_ref": "主语",
    "object_ref": "对象",
}


def jload(value: str | None) -> dict:
    return json.loads(value or "{}")


def stable_id(prefix: str, *parts: object) -> str:
    raw = json.dumps(parts, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return f"{prefix}:{hashlib.sha256(raw.encode('utf-8')).hexdigest()[:24]}"


def input_fingerprint(con: sqlite3.Connection, taxonomy_bytes: bytes, rule_bytes: bytes) -> str:
    """Digest real immutable inputs; never trust a possibly stale metadata digest."""
    digest = hashlib.sha256(b"nano-graph-projection-v10\0" + taxonomy_bytes + b"\0rules\0" + rule_bytes)
    for table in ("record", "support", "nk_concept", "nk_identity", "nk_classification",
                  "nk_claim", "nk_quantity", "nk_review", "nk_meta"):
        digest.update(("\0" + table + "\0").encode())
        columns = [r[1] for r in con.execute(f"pragma table_info({table})")]
        order = ",".join(f'"{x}"' for x in columns)
        for row in con.execute(f"select * from {table} order by {order}"):
            digest.update(json.dumps(list(row), ensure_ascii=False, separators=(",", ":")).encode())
            digest.update(b"\n")
    return digest.hexdigest()


def label_for(kind: str, payload: dict, fallback: str) -> str:
    keys = {
        "experiments": ("name",),
        "samples": ("raw_name", "name"),
        "steps": ("name",),
        "conditions": ("raw_name", "property"),
        "measurements": ("property", "raw_name"),
        "hypotheses": ("hypothesis", "target_system"),
    }.get(kind, ("canonical_name", "name", "raw_name"))
    base = next((str(payload[k]) for k in keys if payload.get(k)), fallback)
    if kind in {"conditions", "measurements"} and payload.get("raw_value") is not None:
        base += f": {payload['raw_value']}"
    return base


def record_domain(kind: str) -> tuple[str, str]:
    return {
        "experiments": ("process", "process/unclassified_pending"),
        "samples": ("material", "material/unclassified_pending"),
        "steps": ("process", "process/unclassified_pending"),
        "conditions": ("quantity_property", "quantity_property/unclassified_pending"),
        "measurements": ("quantity_property", "quantity_property/unclassified_pending"),
        "hypotheses": ("mechanism", "mechanism/unclassified_pending"),
    }.get(kind, ("unclassified", "unclassified"))


def record_form(kind: str) -> str:
    return {"hypotheses": "hypothesis"}.get(kind, kind.rstrip("s"))


def main() -> None:
    parser = argparse.ArgumentParser(description="构建规范化图谱投影")
    parser.add_argument("--db", type=Path, default=DEFAULT_DB)
    parser.add_argument("--if-stale", action="store_true", help="输入与构建规则未变化时复用现有投影")
    args = parser.parse_args()
    con = sqlite3.connect(args.db, timeout=30)
    con.row_factory = sqlite3.Row
    # WAL keeps the current graph readable while a new entity projection is
    # assembled.  The busy timeout serializes concurrent writers instead of
    # failing immediately with "database is locked".
    con.execute("PRAGMA busy_timeout=30000")
    journal_mode = con.execute("PRAGMA journal_mode=WAL").fetchone()[0]
    if str(journal_mode).lower() != "wal":
        raise RuntimeError(f"无法启用 WAL，当前 journal_mode={journal_mode}")
    con.execute("PRAGMA synchronous=NORMAL")
    con.execute("PRAGMA wal_autocheckpoint=1000")

    required = {"record", "support", "nk_concept", "nk_identity", "nk_classification", "nk_claim", "nk_quantity", "nk_meta"}
    present = {r[0] for r in con.execute("select name from sqlite_master where type='table'")}
    missing = sorted(required - present)
    if missing:
        raise SystemExit("缺少 v3.1 归一化表：" + ", ".join(missing))

    taxonomy_bytes = TAXONOMY.read_bytes()
    taxonomy = jload(taxonomy_bytes.decode("utf-8"))
    rule_bytes = Path(__file__).read_bytes()
    actual_input_fingerprint = input_fingerprint(con, taxonomy_bytes, rule_bytes)
    previous_built_at = None
    if "nk_graph_meta" in present:
        previous = con.execute("select value from nk_graph_meta where key='summary'").fetchone()
        if previous:
            previous_meta = jload(previous[0])
            if previous_meta.get("input_fingerprint") == actual_input_fingerprint:
                previous_built_at = previous_meta.get("built_at")
                if args.if_stale:
                    print(json.dumps({"database": str(args.db.resolve()), "reused": True,
                                      "input_fingerprint": actual_input_fingerprint}, ensure_ascii=False))
                    con.close()
                    return
    category_labels = {c["id"]: c["zh"] for c in taxonomy["categories"]}
    category_defs = {c["id"]: c for c in taxonomy["categories"]}
    records = {r["id"]: dict(r) | {"data": jload(r["payload"])} for r in con.execute("select * from record")}
    record_versions = {rid: hashlib.sha256(json.dumps(
        [r["id"], r["doi"], r["kind"], r["local_id"], r["payload"]],
        ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()
                       for rid, r in records.items()}
    local: dict[tuple[str, str], list[str]] = defaultdict(list)
    for rid, r in records.items():
        local[(r["doi"], r["local_id"])].append(rid)

    identities = {r["record_id"]: r["canonical_id"] for r in con.execute("select record_id,canonical_id from nk_identity")}
    classifications = {r["record_id"]: CATEGORY_COMPAT.get(r["category_path"], r["category_path"])
                       for r in con.execute("select record_id,category_path from nk_classification")}
    claim_norm = {r["record_id"]: jload(r["payload"]) for r in con.execute("select record_id,payload from nk_claim")}
    quantity_norm = {r["record_id"]: jload(r["payload"]) for r in con.execute("select record_id,payload from nk_quantity")}

    nodes: dict[str, dict] = {}
    edges: dict[tuple[str, str, str], dict] = {}
    record_to_projection: dict[str, str] = {}
    concept_members: dict[str, list[str]] = defaultdict(list)
    concept_dois: dict[str, set[str]] = defaultdict(set)
    for rid, cid in identities.items():
        concept_members[cid].append(rid)
        if rid in records:
            concept_dois[cid].add(records[rid]["doi"])

    def concept_node_id(cid: str) -> str:
        return "concept:" + cid

    concept_groups: dict[tuple[str, str, str], list[tuple[str, dict]]] = defaultdict(list)
    for row in con.execute("select id,payload from nk_concept order by id"):
        data = jload(row["payload"])
        name = str(data.get("name") or row["id"]).strip()
        path = CATEGORY_COMPAT.get(data.get("category") or "unclassified", data.get("category") or "unclassified")
        # nk_concept is the approved identity boundary.  Equal display names
        # are review candidates, never an implicit merge key.
        concept_groups[(row["id"], path, "registered_identity")].append((row["id"], data))

    display_merged_groups = 0
    display_merged_source_concepts = 0
    for (_, path, _), group in sorted(concept_groups.items()):
        source_cids = sorted(cid for cid, _ in group)
        data = group[0][1]
        if len(group) > 1:
            display_merged_groups += 1
            display_merged_source_concepts += len(group)
            cid = stable_id("display-concept", path, data.get("name"), source_cids)
        else:
            cid = source_cids[0]
        domain = path.split("/", 1)[0]
        members = sorted(rid for source_cid in source_cids for rid in concept_members.get(source_cid, []))
        aliases = sorted({str(x) for _, item in group for x in item.get("aliases", []) if x})
        dois = sorted({doi for source_cid in source_cids for doi in concept_dois.get(source_cid, set())})
        nodes[concept_node_id(cid)] = {
            "id": concept_node_id(cid),
            "node_type": "canonical_concept",
            "label": data.get("name") or cid,
            "domain": domain,
            "category_path": path,
            "payload": {
                **data,
                "canonical_id": cid,
                "source_canonical_ids": source_cids,
                "display_merge_status": "exact_name_same_category" if len(group) > 1 else "not_merged",
                "academic_domain": domain,
                "academic_domain_label": DOMAIN_LABELS.get(domain, domain),
                "category_path": path,
                "category_label": category_labels.get(path, path),
                "aliases": aliases,
                "mention_count": len(members),
                "member_record_ids": members,
                "dois": dois,
                "record_form": "concept",
                "evidence_state": "reference_only",
            },
        }
        for rid in members:
            record_to_projection[rid] = concept_node_id(cid)

    # Context records remain distinct. Evidence and entity mentions are not
    # canvas nodes; claims are aggregated into fact nodes below.
    for rid, r in records.items():
        if r["kind"] in {"entities", "evidence", "claims"}:
            continue
        domain, path = record_domain(r["kind"])
        details = dict(r["data"])
        details.update({
            "doi": r["doi"],
            "source_record_id": rid,
            "record_form": record_form(r["kind"]),
            "academic_domain": domain,
            "academic_domain_label": DOMAIN_LABELS[domain],
            "category_path": path,
            "category_label": category_labels.get(path, path),
        })
        if rid in quantity_norm:
            q = dict(quantity_norm[rid])
            if q.get("status") == "converted_from_raw":
                q["linear_conversion"] = f"y = ({q.get('factor', '1')}) x + ({q.get('offset', '0')})"
                q["uncertainty_rule"] = "u_y = |a| u_x（a 为常数时）"
            details["quantity_normalization"] = q
        nodes[rid] = {
            "id": rid,
            "node_type": record_form(r["kind"]),
            "label": label_for(r["kind"], r["data"], r["local_id"]),
            "domain": domain,
            "category_path": path,
            "payload": details,
        }
        record_to_projection[rid] = rid

    def resolve(doi: str, field: str, value: str) -> list[str]:
        kind = REF_KIND.get(field)
        if kind:
            rid = f"{doi}::{kind}::{value}"
            return [record_to_projection[rid]] if rid in record_to_projection else []
        candidates = local.get((doi, value), [])
        projected = [record_to_projection[rid] for rid in candidates if rid in record_to_projection]
        return sorted(set(projected))

    def add_edge(source: str, target: str, relation: str, *member_ids: str, **payload: object) -> None:
        if not source or not target:
            return
        key = (source, target, relation)
        if key not in edges:
            edges[key] = {
                "id": stable_id("edge", *key), "source_id": source, "target_id": target,
                "relation": relation, "members": [], "payload": dict(payload),
            }
        for member_id in member_ids:
            if member_id not in edges[key]["members"]:
                edges[key]["members"].append(member_id)

    claim_groups: dict[str, dict] = {}
    claim_to_fact: dict[str, str] = {}
    for rid, r in records.items():
        if r["kind"] != "claims":
            continue
        p = r["data"]
        norm = claim_norm.get(rid, {})
        subject_targets = resolve(r["doi"], "subject_ref", str(p.get("subject_ref") or ""))
        object_targets: set[str] = set()

        def collect_refs(obj: object) -> None:
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if isinstance(value, str) and (key.endswith("_ref") or key in {"subject_ref", "object_ref"}):
                        object_targets.update(resolve(r["doi"], key, value))
                    elif isinstance(value, (dict, list)):
                        collect_refs(value)
            elif isinstance(obj, list):
                for item in obj:
                    collect_refs(item)

        collect_refs(p.get("object"))
        status = norm.get("predicate_status") or "unmapped"
        family = norm.get("relation_family") or "other"
        if status == "controlled_exact" and norm.get("predicate_canonical"):
            relation = str(norm["predicate_canonical"])
        else:
            relation = f"待定关系族：{family}"
        signature = stable_id(
            "fact", r["doi"], sorted(subject_targets), relation, p.get("object"),
            p.get("experiment_ref"), p.get("sample_ref"),
        )
        group = claim_groups.setdefault(signature, {
            "members": [], "dois": set(), "subjects": set(), "objects": set(),
            "original_predicates": set(), "evidence_ids": set(), "payloads": [],
            "relation": relation, "family": family, "status": status,
        })
        group["members"].append(rid)
        group["dois"].add(r["doi"])
        group["subjects"].update(subject_targets)
        group["objects"].update(object_targets)
        group["original_predicates"].add(str(p.get("predicate") or norm.get("predicate_original") or ""))
        group["evidence_ids"].update(p.get("evidence_ids") or [])
        group["payloads"].append(p)
        claim_to_fact[rid] = signature

    for fact_id, g in claim_groups.items():
        first = g["payloads"][0]
        domain = {
            "process": "process", "structure": "structure", "explanation": "mechanism",
            "computation": "computation",
        }.get(g["family"], "quantity_property")
        nodes[fact_id] = {
            "id": fact_id, "node_type": "fact", "label": g["relation"],
            "domain": domain, "category_path": domain,
            "payload": {
                "relation": g["relation"], "relation_family": g["family"],
                "predicate_status": g["status"],
                "original_predicates": sorted(x for x in g["original_predicates"] if x),
                "object_original": first.get("object"),
                "statement_kind": first.get("statement_kind"),
                "support_status": first.get("support_status"),
                "member_claim_ids": sorted(g["members"]),
                "claim_count": len(g["members"]), "dois": sorted(g["dois"]),
                "record_form": "fact", "academic_domain": domain,
                "academic_domain_label": DOMAIN_LABELS[domain],
                "evidence_state": "RAG_reference_only",
            },
        }
        for member in g["members"]:
            record_to_projection[member] = fact_id
        for source in sorted(g["subjects"]):
            add_edge(source, fact_id, g["relation"], *g["members"], predicate_status=g["status"], relation_family=g["family"])
        for target in sorted(g["objects"]):
            add_edge(fact_id, target, "对象", *g["members"])
        for field, relation in (("experiment_ref", "实验范围"), ("sample_ref", "样品范围")):
            value = first.get(field)
            if isinstance(value, str):
                for target in resolve(next(iter(g["dois"])), field, value):
                    add_edge(fact_id, target, relation, *g["members"])

    # Project explicit structured references for context records.  Prose is
    # never interpreted as an identifier.
    for rid, r in records.items():
        if r["kind"] in {"entities", "evidence", "claims"} or rid not in record_to_projection:
            continue
        source = record_to_projection[rid]

        def walk(obj: object) -> None:
            if isinstance(obj, dict):
                for key, value in obj.items():
                    if key in {"evidence_id", "evidence_ids", "supporting_evidence_ids", "opposing_evidence_ids"}:
                        continue
                    if key == "reagent_refs" and isinstance(value, list):
                        for item in value:
                            if isinstance(item, str):
                                for target in resolve(r["doi"], "entity_ref", item):
                                    add_edge(source, target, REF_LABEL[key], rid)
                    elif isinstance(value, str) and (key.endswith("_ref") or key in {"subject_ref", "object_ref"}):
                        for target in resolve(r["doi"], key, value):
                            add_edge(source, target, REF_LABEL.get(key, key), rid)
                    elif isinstance(value, (dict, list)):
                        walk(value)
            elif isinstance(obj, list):
                for item in obj:
                    walk(item)

        walk(r["data"])

    # Independently enumerate every scalar leaf under *_ref / *_refs.  The
    # JSON path (including list position) is part of the immutable event ID.
    source_digest = actual_input_fingerprint
    relation_events: list[dict] = []

    def scalar_leaves(value: object, path: str):
        if isinstance(value, list):
            for i, item in enumerate(value):
                yield from scalar_leaves(item, f"{path}[{i}]")
        elif isinstance(value, str):
            yield path, value

    def walk_relation_refs(obj: object, path: str = "$"):
        if isinstance(obj, dict):
            for field, value in obj.items():
                child = f"{path}.{field}"
                if field.endswith("_ref") or field.endswith("_refs"):
                    for leaf_path, leaf in scalar_leaves(value, child):
                        yield leaf_path, field, leaf
                elif isinstance(value, (dict, list)):
                    yield from walk_relation_refs(value, child)
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                yield from walk_relation_refs(value, f"{path}[{i}]")

    for rid, r in records.items():
        if r["kind"] == "evidence" or rid not in record_to_projection:
            continue
        for field_path, field, value in walk_relation_refs(r["data"]):
            candidates = local.get((r["doi"], value), [])
            targets = sorted(record_to_projection[x] for x in candidates if x in record_to_projection)
            event_id = stable_id("relation-event", record_versions[rid], rid, field_path, field, value)
            status = "mapped" if len(targets) == 1 else ("ambiguous" if targets else "unresolved")
            target_kind = records[candidates[0]]["kind"] if len(candidates) == 1 else None
            relation = ("使用输入样品" if field == "reagent_refs" and target_kind == "samples"
                        else REF_LABEL.get(field, field))
            relation_events.append({
                "event_id": event_id, "source_record_id": rid, "source_kind": r["kind"],
                "source_version": record_versions[rid],
                "field_path": field_path, "field_name": field, "raw_value": value,
                "original_source_id": rid, "original_target_ids": candidates,
                "source_id": record_to_projection[rid], "target_ids": targets,
                "relation": relation, "mapping_status": status,
            })

    # The browsable groups are a reversible projection of the event ledger.
    edges = {}
    for event in relation_events:
        if event["mapping_status"] != "mapped":
            continue
        for target in event["target_ids"]:
            add_edge(event["source_id"], target, event["relation"], event["event_id"],
                     field_name=event["field_name"], mapping_status=event["mapping_status"])

    evidence_records = {rid: r for rid, r in records.items() if r["kind"] == "evidence"}
    evidence_refs: list[dict] = []

    def walk_evidence_refs(obj: object, path: str = "$"):
        if isinstance(obj, dict):
            for field, value in obj.items():
                child = f"{path}.{field}"
                if field == "evidence_id" or field.endswith("evidence_ids"):
                    for leaf_path, leaf in scalar_leaves(value, child):
                        yield leaf_path, field, leaf
                elif isinstance(value, (dict, list)):
                    yield from walk_evidence_refs(value, child)
        elif isinstance(obj, list):
            for i, value in enumerate(obj):
                yield from walk_evidence_refs(value, f"{path}[{i}]")

    role_map = {
        "supporting_evidence_ids": "supporting", "opposing_evidence_ids": "opposing",
        "competing_mechanism_evidence_ids": "competing_mechanism", "evidence_ids": "evidence",
        "evidence_id": "evidence",
    }
    for rid, r in records.items():
        if r["kind"] == "evidence" or rid not in record_to_projection:
            continue
        for field_path, field, evidence_local_id in walk_evidence_refs(r["data"]):
            evidence_id = f"{r['doi']}::evidence::{evidence_local_id}"
            ev = evidence_records.get(evidence_id)
            e = ev["data"] if ev else {}
            role = ("competing_mechanism" if "competing_mechanism_evidence" in field_path
                    else role_map.get(field, field))
            evidence_refs.append({
                "link_id": stable_id("evidence-link", record_versions[rid], rid, field_path, field, evidence_local_id),
                "owner_id": record_to_projection[rid], "owner_record_id": rid,
                "source_version": record_versions[rid],
                "evidence_id": evidence_id, "role": role,
                "field_path": field_path, "field_name": field, "ordinal": field_path,
                "doi": ev["doi"] if ev else r["doi"], "document_id": e.get("document_id"), "chunk_id": e.get("chunk_id"),
                "page_start": e.get("page_start"), "page_end": e.get("page_end"),
                "start": e.get("start"), "end": e.get("end"), "match_status": e.get("match_status"),
            })
    by_owner: dict[str, list[str]] = defaultdict(list)
    for item in evidence_refs:
        by_owner[item["owner_id"]].append(item["evidence_id"])
    for owner, ids in by_owner.items():
        if owner in nodes:
            nodes[owner]["payload"]["evidence_ref_count"] = len(ids)
            nodes[owner]["payload"]["evidence_record_ids"] = sorted(ids)

    quantity_status_counts = Counter(q.get("status") or "missing_status" for q in quantity_norm.values())
    converted_quantities = [q for q in quantity_norm.values() if q.get("status") == "converted_from_raw"]
    non_identity_conversions = [q for q in converted_quantities
                                if str(q.get("factor", "1")) != "1" or str(q.get("offset", "0")) != "0"]
    identity_conversions = [q for q in converted_quantities if q not in non_identity_conversions]
    uncertainty_converted = [q for q in quantity_norm.values()
                             if q.get("uncertainty_original") not in (None, "") and q.get("uncertainty") not in (None, "")]
    quantity_audit = {
        "total": len(quantity_norm), **dict(quantity_status_counts),
        "non_identity_linear_conversion": len(non_identity_conversions),
        "identity_same_unit": sum(q.get("raw_unit") == q.get("unit") for q in identity_conversions),
        "identity_unit_completion_or_notation": sum(q.get("raw_unit") != q.get("unit") for q in identity_conversions),
        "uncertainty_present_and_converted_inline": len(uncertainty_converted),
        "qualitative_uncertainty_source_unit_retained": sum(
            q.get("uncertainty_status") == "source_unit_retained" for q in quantity_norm.values()),
        "source_fingerprint": actual_input_fingerprint,
        "status": "computed_from_nk_quantity; scientific ambiguity remains pending",
    }

    meta_input = jload(con.execute("select value from nk_meta where key='summary'").fetchone()[0])
    graph_meta = {
        "version": "nano-graph-projection-v10.0",
        "built_at": previous_built_at or datetime.now(timezone.utc).isoformat(),
        "input_fingerprint": actual_input_fingerprint,
        "builder_sha256": hashlib.sha256(rule_bytes).hexdigest(),
        "normalization_version": meta_input.get("version"),
        "source_digest": meta_input.get("source_digest"),
        "semantic_acceptance": False,
        "source_records_preserved": len(records),
        "support_rows_preserved": con.execute("select count(*) from support").fetchone()[0],
        "domain_labels": DOMAIN_LABELS,
        "domain_counts": Counter(n["domain"] for n in nodes.values() if n["node_type"] == "canonical_concept"),
        "category_counts": Counter(n["category_path"] for n in nodes.values() if n["node_type"] == "canonical_concept"),
        "category_labels": category_labels,
        "category_definitions": category_defs,
        "node_counts": Counter(n["node_type"] for n in nodes.values()),
        "edge_count": len(edges),
        "relation_event_count": len(relation_events),
        "evidence_ref_count": len(evidence_refs),
        "display_merged_concept_groups": display_merged_groups,
        "display_merged_source_concepts": display_merged_source_concepts,
        "relation_policy": {
            "controlled_exact": "仅 52 条已核实精确谓词可作为受控关系名",
            "family_only": "关系族只用于导航，不能冒充精确谓词",
            "endpoint_migration": "实体提及端点迁移到规范概念；关系不做数值求和",
        },
        "linear_conversion_policy": {
            "quantity": "y = a*x + b；常系数不确定度 u_y = |a|u_x",
            "regression": "若 y=m*x+n, x'=c*x+d, y'=a*y+b，则 m'=a*m/c，n'=a*n+b-a*m*d/c",
            "boundary": "相关性、近似值与可推导值均不构成实体身份相同",
        },
        "quantity_audit": quantity_audit,
    }
    event_by_id = {event["event_id"]: event for event in relation_events}

    with con:
        con.executescript("""
        BEGIN IMMEDIATE;
        DROP TABLE IF EXISTS nk_graph_node;
        DROP TABLE IF EXISTS nk_graph_edge;
        DROP TABLE IF EXISTS nk_relation_event;
        DROP TABLE IF EXISTS nk_relation_mapping;
        DROP TABLE IF EXISTS nk_relation_group_member;
        DROP TABLE IF EXISTS nk_relation_endpoint;
        DROP TABLE IF EXISTS nk_evidence_link;
        DROP TABLE IF EXISTS nk_evidence_ref;
        DROP TABLE IF EXISTS nk_graph_meta;
        CREATE TABLE nk_graph_node(
            id TEXT PRIMARY KEY, node_type TEXT NOT NULL, label TEXT NOT NULL,
            domain TEXT NOT NULL, category_path TEXT NOT NULL, payload TEXT NOT NULL
        );
        CREATE TABLE nk_graph_edge(
            id TEXT PRIMARY KEY, source_id TEXT NOT NULL, target_id TEXT NOT NULL,
            relation TEXT NOT NULL, member_count INTEGER NOT NULL, payload TEXT NOT NULL
        );
        CREATE TABLE nk_relation_event(
            event_id TEXT PRIMARY KEY, source_record_id TEXT NOT NULL, source_kind TEXT NOT NULL,
            field_path TEXT NOT NULL, field_name TEXT NOT NULL, raw_value TEXT NOT NULL,
            original_source_id TEXT NOT NULL, original_target_ids TEXT NOT NULL,
            source_version TEXT NOT NULL
        );
        CREATE TABLE nk_relation_mapping(
            event_id TEXT PRIMARY KEY, source_id TEXT NOT NULL, target_ids TEXT NOT NULL,
            relation TEXT NOT NULL, mapping_status TEXT NOT NULL, rule_version TEXT NOT NULL
        );
        CREATE TABLE nk_relation_group_member(
            group_id TEXT NOT NULL, event_id TEXT NOT NULL,
            PRIMARY KEY(group_id,event_id)
        );
        CREATE TABLE nk_relation_endpoint(
            node_id TEXT NOT NULL, event_id TEXT NOT NULL, direction TEXT NOT NULL,
            other_id TEXT NOT NULL, PRIMARY KEY(node_id,event_id,direction)
        );
        CREATE TABLE nk_evidence_link(
            link_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, owner_record_id TEXT NOT NULL,
            evidence_id TEXT NOT NULL, role TEXT NOT NULL, field_path TEXT NOT NULL,
            field_name TEXT NOT NULL, ordinal TEXT NOT NULL, source_version TEXT NOT NULL
        );
        CREATE TABLE nk_evidence_ref(
            link_id TEXT PRIMARY KEY, owner_id TEXT NOT NULL, evidence_id TEXT NOT NULL, doi TEXT NOT NULL,
            document_id TEXT, chunk_id TEXT, page_start INTEGER, page_end INTEGER,
            start INTEGER, end INTEGER, match_status TEXT, role TEXT NOT NULL,
            field_path TEXT NOT NULL
        );
        CREATE TABLE nk_graph_meta(key TEXT PRIMARY KEY, value TEXT NOT NULL);
        CREATE INDEX idx_nk_graph_node_domain ON nk_graph_node(domain,category_path,node_type);
        CREATE INDEX idx_nk_graph_edge_source ON nk_graph_edge(source_id);
        CREATE INDEX idx_nk_graph_edge_target ON nk_graph_edge(target_id);
        CREATE INDEX idx_nk_relation_source ON nk_relation_mapping(source_id);
        CREATE INDEX idx_nk_relation_target ON nk_relation_mapping(target_ids);
        CREATE INDEX idx_nk_relation_endpoint_node ON nk_relation_endpoint(node_id,event_id);
        CREATE INDEX idx_nk_evidence_link_owner ON nk_evidence_link(owner_id);
        CREATE INDEX idx_nk_evidence_owner ON nk_evidence_ref(owner_id);
        CREATE INDEX idx_nk_evidence_chunk ON nk_evidence_ref(document_id,chunk_id);
        """)
        con.executemany(
            "insert into nk_graph_node values(?,?,?,?,?,?)",
            [(n["id"], n["node_type"], n["label"], n["domain"], n["category_path"],
              json.dumps(n["payload"], ensure_ascii=False, sort_keys=True)) for n in nodes.values()],
        )
        con.executemany(
            "insert into nk_graph_edge values(?,?,?,?,?,?)",
            [(e["id"], e["source_id"], e["target_id"], e["relation"], len(e["members"]),
              json.dumps({**e["payload"], "event_ids": sorted(e["members"]),
                          "source_record_ids": sorted({event_by_id[event_id]["source_record_id"]
                                                       for event_id in e["members"]})},
                         ensure_ascii=False, sort_keys=True))
             for e in edges.values()],
        )
        con.executemany(
            "insert into nk_relation_event values(?,?,?,?,?,?,?,?,?)",
            [(e["event_id"], e["source_record_id"], e["source_kind"], e["field_path"],
              e["field_name"], e["raw_value"], e["original_source_id"],
              json.dumps(e["original_target_ids"], ensure_ascii=False), e["source_version"])
             for e in relation_events],
        )
        con.executemany(
            "insert into nk_relation_mapping values(?,?,?,?,?,?)",
            [(e["event_id"], e["source_id"], json.dumps(e["target_ids"], ensure_ascii=False),
              e["relation"], e["mapping_status"], "relation-mapping-v10") for e in relation_events],
        )
        con.executemany(
            "insert into nk_relation_group_member values(?,?)",
            [(edge["id"], event_id) for edge in edges.values() for event_id in edge["members"]],
        )
        con.executemany(
            "insert into nk_relation_endpoint values(?,?,?,?)",
            ([(node_id, e["event_id"], direction, other_id)
              for e in relation_events if e["mapping_status"] == "mapped"
              for node_id, direction, other_id in (
                  (e["source_id"], "out", e["target_ids"][0]),
                  (e["target_ids"][0], "in", e["source_id"]),
              )]
             + [(e["source_id"], e["event_id"], "pending", "")
                for e in relation_events if e["mapping_status"] != "mapped"]),
        )
        con.executemany(
            "insert into nk_evidence_link values(?,?,?,?,?,?,?,?,?)",
            [(e["link_id"], e["owner_id"], e["owner_record_id"], e["evidence_id"], e["role"],
              e["field_path"], e["field_name"], e["ordinal"], e["source_version"]) for e in evidence_refs],
        )
        con.executemany(
            "insert into nk_evidence_ref values(?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [(e["link_id"], e["owner_id"], e["evidence_id"], e["doi"], e["document_id"], e["chunk_id"],
              e["page_start"], e["page_end"], e["start"], e["end"], e["match_status"],
              e["role"], e["field_path"]) for e in evidence_refs],
        )
        con.execute("insert into nk_graph_meta values('summary',?)", (json.dumps(graph_meta, ensure_ascii=False, sort_keys=True),))
        integrity = con.execute("pragma integrity_check").fetchone()[0]
        dangling = con.execute(
            "select count(*) from nk_graph_edge e left join nk_graph_node s on s.id=e.source_id "
            "left join nk_graph_node t on t.id=e.target_id where s.id is null or t.id is null"
        ).fetchone()[0]
        checks = {
            "relation_event_rows": con.execute("select count(*) from nk_relation_event").fetchone()[0] == len(relation_events),
            "relation_mapping_rows": con.execute("select count(*) from nk_relation_mapping").fetchone()[0] == len(relation_events),
            "mapped_group_members": con.execute("select count(*) from nk_relation_group_member").fetchone()[0]
                == sum(1 for e in relation_events if e["mapping_status"] == "mapped"),
            "group_multiplicity": con.execute("select coalesce(sum(member_count),0) from nk_graph_edge").fetchone()[0]
                == con.execute("select count(*) from nk_relation_group_member").fetchone()[0],
            "relation_endpoints": con.execute("select count(*) from nk_relation_endpoint").fetchone()[0]
                == 2 * sum(1 for e in relation_events if e["mapping_status"] == "mapped")
                   + sum(1 for e in relation_events if e["mapping_status"] != "mapped"),
            "evidence_links": con.execute("select count(*) from nk_evidence_link").fetchone()[0] == len(evidence_refs),
            "evidence_refs": con.execute("select count(*) from nk_evidence_ref").fetchone()[0] == len(evidence_refs),
        }
        if integrity != "ok" or dangling or not all(checks.values()):
            raise RuntimeError(json.dumps({"integrity": integrity, "dangling": dangling, "checks": checks},
                                          ensure_ascii=False, sort_keys=True))
    print(json.dumps({
        "database": str(args.db.resolve()), "nodes": len(nodes), "edges": len(edges),
        "evidence_refs": len(evidence_refs), "dangling_edges": dangling,
        "integrity_check": integrity, "node_counts": graph_meta["node_counts"],
    }, ensure_ascii=False, indent=2))
    con.close()


if __name__ == "__main__":
    main()
