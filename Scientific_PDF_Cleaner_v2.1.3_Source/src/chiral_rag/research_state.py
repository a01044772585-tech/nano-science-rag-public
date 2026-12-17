"""Shared, auditable state for the bounded dual-drive research workflow.

This module owns the data contract only.  It deliberately does not call an LLM,
retriever, graph database, or decision service.  Literature evidence and system
hypotheses occupy separate namespaces so a generated idea cannot accidentally
become a source fact on a later round.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
import hashlib
import json
from pathlib import Path
import sqlite3
from typing import Any, Iterable, Mapping
import uuid


RESEARCH_SCHEMA_VERSION = "research-state-v1"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable(prefix: str, payload: Any, length: int = 20) -> str:
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str,
                         separators=(",", ":")).encode("utf-8")
    return prefix + hashlib.sha256(encoded).hexdigest()[:length]


def _text_hash(row: Mapping[str, Any]) -> str:
    # Storage content_hash includes raw text, page and section metadata.  It is
    # a version identifier, never the digest of the evidence text itself.
    return hashlib.sha256(str(row.get("text_clean") or row.get("text") or "").encode("utf-8")).hexdigest()


class CoverageStatus(str, Enum):
    FOUND = "found"
    NOT_REPORTED = "not_reported"
    NOT_FOUND_YET = "not_found_yet"
    CONFLICTING = "conflicting"
    NOT_APPLICABLE = "not_applicable"


class RelationKind(str, Enum):
    STRUCTURE = "structure"
    SCIENTIFIC_CLAIM = "scientific_claim"
    SYSTEM_HYPOTHESIS = "system_hypothesis"
    UNRESOLVED = "unresolved"


class ClaimKind(str, Enum):
    OBSERVATION = "observation"
    AUTHOR_INTERPRETATION = "author_interpretation"
    INTERVENTION = "intervention"
    SYSTEM_INFERENCE = "system_inference"


class PriorArtStatus(str, Enum):
    NOT_CHECKED = "not_checked"
    LOCAL_ONLY = "local_only"
    EXTERNAL_CHECKED = "external_checked"
    STALE_AFTER_REVISION = "stale_after_revision"
    FAILED = "failed"


@dataclass
class ResearchBudget:
    generation_calls: int = 4
    text_subquestions: int = 4
    bm25_candidates_per_question: int = 160
    dense_candidates_per_question: int = 160
    initial_rerank_pairs: int = 240
    followup_rerank_pairs: int = 120
    graph_initial_scientific_depth: int = 2
    graph_max_scientific_depth: int = 4
    graph_visited_nodes: int = 1500
    graph_candidate_paths: int = 48
    draft_hypotheses: int = 12
    deep_candidates: int = 4
    investigation_rounds: int = 2
    actions_per_round: int = 2
    final_proposals: int = 3
    decision_schedule_calls: int = 2
    decision_final_calls: int = 1


@dataclass
class RunRecord:
    request_id: str
    goal: str
    constraints: dict[str, Any] = field(default_factory=dict)
    user_scope: dict[str, Any] = field(default_factory=dict)
    versions: dict[str, str] = field(default_factory=dict)
    budget: ResearchBudget = field(default_factory=ResearchBudget)
    phase: str = "planning"
    created_at: str = field(default_factory=_utc_now)
    updated_at: str = field(default_factory=_utc_now)
    generation_calls: int = 0
    final_answer_started: bool = False
    retrieval_calls_after_final: int = 0


@dataclass
class EvidenceRef:
    evidence_ref_id: str
    document_id: str
    chunk_id: str
    text_hash: str
    text: str
    doi: str = ""
    context_id: str = ""
    document_role: str = ""
    span: Any = None
    experiment_scope: str = ""
    sample_scope: str = ""
    source_version: str = ""
    source_lanes: list[str] = field(default_factory=list)
    retrieval_entries: list[dict[str, Any]] = field(default_factory=list)
    branch_segments: list[dict[str, Any]] = field(default_factory=list)
    protocol_fields: list[str] = field(default_factory=list)
    critical_group_id: str = ""
    quality_flags: list[str] = field(default_factory=list)
    stale: bool = False

    @classmethod
    def from_hit(cls, hit: Mapping[str, Any], lane: str, *, entry: str = "") -> "EvidenceRef":
        document_id = str(hit.get("document_id") or "")
        chunk_id = str(hit.get("chunk_id") or "")
        text_hash = _text_hash(hit)
        # One immutable chunk is one primary source even when text and graph
        # lanes point to different spans within it.  Span provenance is retained
        # below but does not create an extra independent vote.
        evidence_ref_id = _stable("ER_", [document_id, chunk_id, text_hash])
        entries = [{"lane": lane, "entry": entry,
                    "source_version": str(hit.get("source_version") or hit.get("content_hash") or text_hash),
                    "span": hit.get("span"),
                    "experiment_scope": str(hit.get("experiment_ref") or ""),
                    "sample_scope": str(hit.get("sample_ref") or hit.get("branch_assignment") or ""),
                    "protocol_fields": list(hit.get("protocol_fields") or [])}]
        return cls(
            evidence_ref_id=evidence_ref_id,
            document_id=document_id,
            chunk_id=chunk_id,
            text_hash=text_hash,
            text=str(hit.get("text_clean") or hit.get("text") or ""),
            doi=str(hit.get("doi") or ""),
            context_id=str(hit.get("context_id") or ""),
            document_role=str(hit.get("document_role") or ""),
            span=hit.get("span"),
            experiment_scope=str(hit.get("experiment_ref") or ""),
            sample_scope=str(hit.get("sample_ref") or hit.get("branch_assignment") or ""),
            source_version=str(hit.get("source_version") or hit.get("content_hash") or text_hash),
            source_lanes=[lane],
            retrieval_entries=entries,
            branch_segments=list(hit.get("source_branch_segments") or []),
            protocol_fields=list(hit.get("protocol_fields") or []),
            critical_group_id=str(hit.get("critical_evidence_group_id") or ""),
            quality_flags=list(hit.get("source_quality_flags") or []),
        )


@dataclass
class Claim:
    claim_id: str
    statement: str
    predicate: str = ""
    conditions: dict[str, Any] = field(default_factory=dict)
    measurement: dict[str, Any] = field(default_factory=dict)
    claim_kind: str = ClaimKind.OBSERVATION.value
    supporting_evidence_ids: list[str] = field(default_factory=list)
    opposing_evidence_ids: list[str] = field(default_factory=list)
    source_dependencies: list[str] = field(default_factory=list)
    normalization_precision: str = "unknown"
    scientific_reliability: str = "unassessed"


@dataclass
class RelationStep:
    source: str
    predicate: str
    target: str
    direction: str = "out"
    relation_kind: str = RelationKind.UNRESOLVED.value
    conditions: dict[str, Any] = field(default_factory=dict)
    evidence_ids: list[str] = field(default_factory=list)
    experiment_scope: str = ""
    sample_scope: str = ""


@dataclass
class RelationPath:
    path_id: str
    operator: str
    steps: list[RelationStep]
    boundary: dict[str, Any] = field(default_factory=dict)
    applicability_gaps: list[str] = field(default_factory=list)
    source_lane: str = "graph"
    verified_to_source: bool = False


@dataclass
class ExperimentField:
    name: str
    status: str = CoverageStatus.NOT_FOUND_YET.value
    evidence_ids: list[str] = field(default_factory=list)
    value: Any = None
    notes: str = ""


@dataclass
class ExperimentPacket:
    packet_id: str
    context_id: str
    experiment_branch: str
    sample_branch: str = "unresolved"
    fields: dict[str, ExperimentField] = field(default_factory=dict)
    critical_evidence_groups: list[list[str]] = field(default_factory=list)
    main_source_ids: list[str] = field(default_factory=list)
    supplementary_source_ids: list[str] = field(default_factory=list)
    unresolved_boundaries: list[str] = field(default_factory=list)


@dataclass
class Hypothesis:
    hypothesis_id: str
    target: str
    intervention: str
    expected_mechanism: str
    expected_outcome: str
    premise_ids: list[str] = field(default_factory=list)
    relation_path_ids: list[str] = field(default_factory=list)
    new_inference: str = ""
    competing_explanations: list[str] = field(default_factory=list)
    discriminating_predictions: list[str] = field(default_factory=list)
    falsification_conditions: list[str] = field(default_factory=list)
    execution_gaps: list[str] = field(default_factory=list)
    prior_art_status: str = PriorArtStatus.NOT_CHECKED.value
    prior_art_scope: str = ""
    prior_art_matches: list[dict[str, Any]] = field(default_factory=list)
    prior_art_gap: str = ""
    feasibility: dict[str, Any] = field(default_factory=dict)
    version: int = 1
    parent_id: str = ""
    mechanism_key: str = ""
    selection_reason: str = ""
    status: str = "draft"
    created_at: str = field(default_factory=_utc_now)

    def revised(self, **changes: Any) -> "Hypothesis":
        data = asdict(self)
        original_id = self.hypothesis_id
        data.update(changes)
        data["parent_id"] = original_id
        data["version"] = self.version + 1
        data["prior_art_status"] = PriorArtStatus.STALE_AFTER_REVISION.value
        data["prior_art_scope"] = ""
        data["prior_art_matches"] = []
        data["prior_art_gap"] = "修订后的假说需要重新核查已有工作"
        data["created_at"] = _utc_now()
        data["hypothesis_id"] = _stable("HYP_", [original_id, data["version"], data["intervention"],
                                                    data["expected_mechanism"], data["expected_outcome"]])
        return Hypothesis(**data)


@dataclass
class ActionLog:
    action_id: str
    action: str
    target_id: str
    scope: dict[str, Any]
    input_state_fingerprint: str
    round_index: int = 0
    elapsed_ms: float = 0.0
    token_usage: dict[str, int] = field(default_factory=dict)
    effective_additions: dict[str, int] = field(default_factory=dict)
    status: str = "planned"
    reason: str = ""
    created_at: str = field(default_factory=_utc_now)


@dataclass
class CandidateLedger:
    candidate_ids: list[str] = field(default_factory=list)
    transitions: list[dict[str, Any]] = field(default_factory=list)
    unvisited_frontiers: list[dict[str, Any]] = field(default_factory=list)
    pending_questions: list[str] = field(default_factory=list)
    eliminated: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class ResearchState:
    run: RunRecord
    evidence: dict[str, EvidenceRef] = field(default_factory=dict)
    claims: dict[str, Claim] = field(default_factory=dict)
    relation_paths: dict[str, RelationPath] = field(default_factory=dict)
    experiment_packets: dict[str, ExperimentPacket] = field(default_factory=dict)
    hypotheses: dict[str, Hypothesis] = field(default_factory=dict)
    actions: list[ActionLog] = field(default_factory=list)
    ledger: CandidateLedger = field(default_factory=CandidateLedger)
    degradation: dict[str, str] = field(default_factory=dict)
    gaps: list[dict[str, Any]] = field(default_factory=list)
    visited: dict[str, list[str]] = field(default_factory=lambda: {"text_queries": [], "graph_nodes": [], "graph_edges": []})
    source_mismatches: list[dict[str, Any]] = field(default_factory=list)
    schema_version: str = RESEARCH_SCHEMA_VERSION

    @classmethod
    def create(cls, goal: str, *, constraints: Mapping[str, Any] | None = None,
               user_scope: Mapping[str, Any] | None = None,
               versions: Mapping[str, str] | None = None,
               budget: ResearchBudget | None = None,
               request_id: str = "") -> "ResearchState":
        return cls(RunRecord(
            request_id=request_id or uuid.uuid4().hex,
            goal=goal,
            constraints=dict(constraints or {}),
            user_scope=dict(user_scope or {}),
            versions=dict(versions or {}),
            budget=budget or ResearchBudget(),
        ))

    def add_evidence(self, hit: Mapping[str, Any], lane: str, *, entry: str = "") -> str | None:
        candidate = EvidenceRef.from_hit(hit, lane, entry=entry)
        supplied_text_hash = str(hit.get("source_text_hash") or "")
        if supplied_text_hash and supplied_text_hash != candidate.text_hash:
            self.source_mismatches.append({
                "document_id": candidate.document_id, "chunk_id": candidate.chunk_id,
                "expected": supplied_text_hash, "actual": candidate.text_hash,
                "lane": lane, "reason": "source_text_hash_mismatch",
            })
            return None
        expected_hash = str(hit.get("expected_content_hash") or "")
        # Graph expected_content_hash refers to the immutable stored record.
        # Text-only callers historically provide a text digest, so preserve
        # that check when there is no explicit storage version.
        actual_version = str(hit.get("content_hash") or candidate.text_hash)
        if expected_hash and expected_hash != actual_version:
            self.source_mismatches.append({
                "document_id": candidate.document_id, "chunk_id": candidate.chunk_id,
                "expected": expected_hash, "actual": actual_version,
                "lane": lane, "reason": "source_version_mismatch",
            })
            return None
        same_location = next((row for row in self.evidence.values()
                              if row.document_id == candidate.document_id and row.chunk_id == candidate.chunk_id), None)
        if same_location and same_location.text_hash != candidate.text_hash:
            self.source_mismatches.append({
                "document_id": candidate.document_id, "chunk_id": candidate.chunk_id,
                "expected": same_location.text_hash, "actual": candidate.text_hash,
                "lane": lane, "reason": "changed_source_not_merged",
            })
            return None
        current = self.evidence.get(candidate.evidence_ref_id)
        if current is None:
            self.evidence[candidate.evidence_ref_id] = candidate
            self._attach_experiment_packets(candidate)
            return candidate.evidence_ref_id
        if lane not in current.source_lanes:
            current.source_lanes.append(lane)
        for item in candidate.retrieval_entries:
            if item not in current.retrieval_entries:
                current.retrieval_entries.append(item)
        # Attach this scoped view before merging source metadata.  Otherwise
        # fields from sample II could be assigned to sample I by the union.
        self._attach_experiment_packets(candidate)
        for segment in candidate.branch_segments:
            if segment not in current.branch_segments:
                current.branch_segments.append(segment)
        for field_name in ("sample_scope", "experiment_scope"):
            old_scope = getattr(current, field_name)
            new_scope = getattr(candidate, field_name)
            if new_scope and not old_scope:
                setattr(current, field_name, new_scope)
            elif new_scope and old_scope != new_scope:
                setattr(current, field_name, "multiple_scopes")
        current.protocol_fields = list(dict.fromkeys(current.protocol_fields + candidate.protocol_fields))
        current.quality_flags = list(dict.fromkeys(current.quality_flags + candidate.quality_flags))
        return current.evidence_ref_id

    def _attach_experiment_packets(self, evidence: EvidenceRef) -> None:
        if not evidence.protocol_fields:
            return
        explicit_labels = []
        for segment in evidence.branch_segments:
            for label in segment.get("branch_labels") or []:
                if label not in explicit_labels:
                    explicit_labels.append(label)
        branch_specs: list[tuple[str, list[str], bool]] = []
        if explicit_labels:
            for label in explicit_labels:
                fields = list(dict.fromkeys(
                    field_name
                    for segment in evidence.branch_segments
                    if label in (segment.get("branch_labels") or [])
                    for field_name in segment.get("field_labels") or []
                ))
                branch_specs.append((label, fields, False))
            common_fields = list(dict.fromkeys(
                field_name
                for segment in evidence.branch_segments
                if segment.get("scope") == "unresolved_common"
                for field_name in segment.get("field_labels") or []
            ))
            if common_fields:
                branch_specs.append(("unresolved_common", common_fields, True))
        else:
            branch_specs.append((evidence.sample_scope or "unresolved", evidence.protocol_fields, True))
        for branch, fields, unresolved in branch_specs:
            packet_id = _stable("EP_", [evidence.context_id or evidence.document_id,
                                         evidence.experiment_scope or "unresolved", branch])
            packet = self.experiment_packets.get(packet_id)
            if packet is None:
                packet = ExperimentPacket(
                    packet_id=packet_id,
                    context_id=evidence.context_id,
                    experiment_branch=evidence.experiment_scope or "unresolved",
                    sample_branch=branch,
                )
                self.experiment_packets[packet_id] = packet
            for field_name in fields:
                current = packet.fields.get(field_name)
                if current is None:
                    packet.fields[field_name] = ExperimentField(
                        name=field_name, status=CoverageStatus.FOUND.value,
                        evidence_ids=[evidence.evidence_ref_id],
                    )
                elif evidence.evidence_ref_id not in current.evidence_ids:
                    current.evidence_ids.append(evidence.evidence_ref_id)
            if evidence.critical_group_id:
                group = [evidence.evidence_ref_id]
                if group not in packet.critical_evidence_groups:
                    packet.critical_evidence_groups.append(group)
            destination = (packet.supplementary_source_ids
                           if evidence.document_role == "supplementary"
                           else packet.main_source_ids)
            if evidence.evidence_ref_id not in destination:
                destination.append(evidence.evidence_ref_id)
            if unresolved:
                note = "source scope is unresolved; values must not be copied into explicit sample branches"
                if note not in packet.unresolved_boundaries:
                    packet.unresolved_boundaries.append(note)

    def add_claim(self, statement: str, *, predicate: str = "", evidence_ids: Iterable[str] = (),
                  claim_kind: str = ClaimKind.OBSERVATION.value, **values: Any) -> str:
        ids = [value for value in evidence_ids if value in self.evidence]
        claim_id = _stable("CL_", [statement, predicate, ids, claim_kind])
        self.claims[claim_id] = Claim(claim_id, statement, predicate=predicate,
                                      supporting_evidence_ids=ids, claim_kind=claim_kind, **values)
        return claim_id

    def add_relation_path(self, operator: str, steps: list[RelationStep], **values: Any) -> str:
        path_id = _stable("RP_", [operator, [asdict(step) for step in steps]])
        self.relation_paths[path_id] = RelationPath(path_id, operator, steps, **values)
        return path_id

    def add_hypothesis(self, target: str, intervention: str, mechanism: str, outcome: str,
                       **values: Any) -> str:
        hypothesis_id = _stable("HYP_", [self.run.request_id, target, intervention, mechanism, outcome])
        hypothesis = Hypothesis(hypothesis_id, target, intervention, mechanism, outcome, **values)
        self.hypotheses[hypothesis_id] = hypothesis
        if hypothesis_id not in self.ledger.candidate_ids:
            self.ledger.candidate_ids.append(hypothesis_id)
        return hypothesis_id

    def revise_hypothesis(self, hypothesis_id: str, **changes: Any) -> str:
        revised = self.hypotheses[hypothesis_id].revised(**changes)
        self.hypotheses[revised.hypothesis_id] = revised
        self.ledger.candidate_ids.append(revised.hypothesis_id)
        self.ledger.transitions.append({"from": hypothesis_id, "to": revised.hypothesis_id,
                                        "reason": "substantive_revision",
                                        "prior_art_reset": True, "at": _utc_now()})
        return revised.hypothesis_id

    def independent_source_count(self, evidence_ids: Iterable[str]) -> int:
        # DOI/context is the primary paper identity.  When experiment scope is
        # known it prevents multiple passages from one experiment counting twice.
        keys = set()
        for evidence_id in evidence_ids:
            row = self.evidence.get(evidence_id)
            if not row:
                continue
            paper = row.doi.casefold() or row.context_id or row.document_id
            keys.add((paper, row.experiment_scope or "paper"))
        return len(keys)

    def state_fingerprint(self) -> str:
        payload = {
            "phase": self.run.phase,
            "evidence": sorted((key, value.text_hash, sorted(value.source_lanes))
                               for key, value in self.evidence.items()),
            "relations": sorted(self.relation_paths),
            "hypotheses": sorted((key, value.version, value.status)
                                 for key, value in self.hypotheses.items()),
            "hypothesis_details": sorted((key, value.prior_art_status,
                                           tuple(value.discriminating_predictions),
                                           tuple(value.execution_gaps))
                                          for key, value in self.hypotheses.items()),
            "gaps": self.gaps,
            "visited": self.visited,
        }
        return _stable("STATE_", payload, 32)

    def effective_counts(self) -> dict[str, int]:
        return {
            "evidence": len(self.evidence),
            "claims": len(self.claims),
            "relation_paths": len(self.relation_paths),
            "hypotheses": len(self.hypotheses),
            "predictions": sum(len(row.discriminating_predictions) for row in self.hypotheses.values()),
        }

    def mark_final_answer_started(self) -> None:
        self.run.final_answer_started = True
        self.run.phase = "final_writing"
        self.run.updated_at = _utc_now()

    def register_retrieval_call(self) -> None:
        if self.run.final_answer_started:
            self.run.retrieval_calls_after_final += 1
            raise RuntimeError("retrieval_after_final_answer_is_forbidden")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class ResearchStateStore:
    """Append-only snapshots in a dedicated SQLite database."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def connect(self) -> sqlite3.Connection:
        connection = sqlite3.connect(self.path)
        connection.row_factory = sqlite3.Row
        connection.executescript("""
        PRAGMA journal_mode=WAL;
        CREATE TABLE IF NOT EXISTS research_runs (
            request_id TEXT PRIMARY KEY,
            schema_version TEXT NOT NULL,
            goal TEXT NOT NULL,
            phase TEXT NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS research_state_snapshots (
            snapshot_id INTEGER PRIMARY KEY AUTOINCREMENT,
            request_id TEXT NOT NULL REFERENCES research_runs(request_id),
            phase TEXT NOT NULL,
            state_fingerprint TEXT NOT NULL,
            state_json TEXT NOT NULL,
            created_at TEXT NOT NULL,
            UNIQUE(request_id, state_fingerprint)
        );
        """)
        return connection

    def save(self, state: ResearchState) -> str:
        state.run.updated_at = _utc_now()
        fingerprint = state.state_fingerprint()
        payload = json.dumps(state.to_dict(), ensure_ascii=False, separators=(",", ":"))
        connection = self.connect()
        try:
            connection.execute(
                """INSERT INTO research_runs(request_id,schema_version,goal,phase,created_at,updated_at)
                VALUES(?,?,?,?,?,?) ON CONFLICT(request_id) DO UPDATE SET
                phase=excluded.phase,updated_at=excluded.updated_at""",
                (state.run.request_id, state.schema_version, state.run.goal, state.run.phase,
                 state.run.created_at, state.run.updated_at),
            )
            connection.execute(
                """INSERT OR IGNORE INTO research_state_snapshots
                (request_id,phase,state_fingerprint,state_json,created_at) VALUES(?,?,?,?,?)""",
                (state.run.request_id, state.run.phase, fingerprint, payload, _utc_now()),
            )
            connection.commit()
        finally:
            connection.close()
        return fingerprint

    def latest_json(self, request_id: str) -> dict[str, Any] | None:
        connection = self.connect()
        try:
            row = connection.execute(
                """SELECT state_json FROM research_state_snapshots
                WHERE request_id=? ORDER BY snapshot_id DESC LIMIT 1""", (request_id,),
            ).fetchone()
        finally:
            connection.close()
        return json.loads(row["state_json"]) if row else None
