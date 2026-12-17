"""Deterministic document-context expansion for experimental protocols.

The online retriever works with immutable source chunks, but a chunk can cover
more than one protocol stage or more than one sample branch.  This module keeps
those distinctions as metadata instead of forcing every passage into one label.
It is intentionally conservative: an unscoped sentence is never silently
assigned to the last sample mentioned in the paragraph.
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from typing import Any, Mapping, Sequence

from .retrieval_engine_v2 import _make_hits


PROTOCOL_ANALYSIS_VERSION = "protocol-analysis-v3-conservative-branches"


_PROTOCOL_STAGES: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("materials_and_stock", re.compile(r"reagent|material|stock solution|glassware|储备液|试剂", re.I)),
    ("seed_preparation", re.compile(r"nucleation|seed|晶种|种子", re.I)),
    ("particle_growth", re.compile(r"synthesi|preparation|growth|procedure|protocol|制备|合成|生长|步骤", re.I)),
    ("purification_storage", re.compile(r"centrifug|wash|purif|redisper|stor|离心|洗涤|纯化|保存", re.I)),
    ("acceptance_troubleshooting", re.compile(r"characteri|uv.?vis|circular dichro|g.?factor|troubleshoot|timing|验收|表征|故障", re.I)),
)

_PROTOCOL_FIELDS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("seed_source_preparation", re.compile(r"seed(?:ed| solution)?|nucleat|晶种|种子", re.I)),
    ("reagents_stocks", re.compile(r"reagent|stock solution|\b(?:CTAB|AA|NaBH4|HAuCl4)\b|试剂|储备液", re.I)),
    ("amounts_concentrations", re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:[numk]?m|M|%|mg|g|kg|[numk]?l|L|mol|equiv)\b|"
        r"\b\d+(?:\.\d+)?\s*(?:μ|µ)\s*(?:l|m|g)\b|用量|浓度", re.I,
    )),
    ("addition_order", re.compile(r"rapid injection|add(?:ed|ing)?|followed by|then|before|after|加入|滴加|随后", re.I)),
    ("time_temperature_conditions", re.compile(
        r"\b\d+(?:\.\d+)?\s*(?:s|sec|min|h|hr|day)s?\b|"
        r"\b-?\d+(?:\.\d+)?\s*(?:°|℃|�)?\s*C\b|incubat|bath|时间|温度", re.I,
    )),
    ("purification_storage", re.compile(r"centrifug|wash|purif|redisper|stor|离心|洗涤|纯化|保存", re.I)),
    ("product_identity", re.compile(r"product|particle|nanorod|helicoid|morpholog|产物|颗粒|形貌", re.I)),
    ("performance_measurement", re.compile(
        r"g.?factor|circular dichro|UV.?vis|yield|performance|measur|characteri|性能|测量|表征", re.I,
    )),
)

# A branch identifier must look like an identifier, not merely be the word
# following ``sample``/``product`` in narrative prose.  In particular, the
# previous broad token pattern turned phrases such as "product was" and
# "product crystal" into sample branches.  Preserve common scientific labels
# (I/II/III, A/B, 1/2, S1, NP-2, all-caps codes) and leave descriptive names
# unresolved unless the source gives them a stronger structured marker.
_ENGLISH_BRANCH_LABEL = (
    r"(?:[IVX]{1,5}|[A-Z]|\d{1,3}|"
    r"[A-Z][A-Z0-9_.-]{0,19}\d[A-Z0-9_.-]{0,19}|"
    r"[A-Z]{2,8})"
)
_BRANCH_PATTERN = re.compile(
    rf"\b(?i:sample|route|branch|product|helicoid)\s+({_ENGLISH_BRANCH_LABEL})\b|"
    r"(?:样品|路线|分支|产物)\s*([一二三四五六七八九十甲乙丙丁0-9]+)",
)

_SENTENCE_PATTERN = re.compile(r"[^.!?。！？]+(?:[.!?。！？]+|$)", re.S)


def protocol_stage_labels(section: str, text: str) -> tuple[str, ...]:
    """Return every supported protocol stage in stable display order."""
    if re.search(r"abstract|introduction|comparison|application|development|key points", section, re.I):
        return ()
    searchable = f"{section}\n{text[:4000]}"
    return tuple(name for name, pattern in _PROTOCOL_STAGES if pattern.search(searchable))


def protocol_field_labels(text: str) -> tuple[str, ...]:
    """Return all recipe/measurement fields explicitly present in ``text``."""
    return tuple(name for name, pattern in _PROTOCOL_FIELDS if pattern.search(text))


def extract_branch_segments(text: str) -> list[dict[str, Any]]:
    """Locate explicit sample/route labels without inheriting ambiguous scope.

    The returned offsets refer to the original chunk text.  Sentences without
    an explicit branch remain ``unresolved_common``; callers may display them as
    shared context but may not copy their values into every branch automatically.
    """
    segments: list[dict[str, Any]] = []
    for match in _SENTENCE_PATTERN.finditer(text):
        sentence = match.group(0)
        branch_matches = list(_BRANCH_PATTERN.finditer(sentence))
        labels = []
        for branch in branch_matches:
            raw = next((value for value in branch.groups() if value), "")
            label = re.sub(r"\s+", " ", raw).strip(" .,:;()[]{}")
            if label and label.casefold() not in {value.casefold() for value in labels}:
                labels.append(label)
        segments.append({
            "start": match.start(),
            "end": match.end(),
            "branch_labels": labels,
            "scope": "explicit_branch" if labels else "unresolved_common",
            "field_labels": list(protocol_field_labels(sentence)),
        })
    return segments


def analyze_protocol_chunk(section: str, text: str) -> dict[str, Any]:
    """Build non-destructive protocol metadata for one immutable source chunk."""
    stages = protocol_stage_labels(section, text)
    fields = protocol_field_labels(text)
    segments = extract_branch_segments(text)
    explicit = []
    for segment in segments:
        for label in segment["branch_labels"]:
            if label.casefold() not in {value.casefold() for value in explicit}:
                explicit.append(label)
    if len(explicit) > 1:
        assignment = "multi_branch_source"
    elif explicit:
        assignment = f"explicit:{explicit[0]}"
    else:
        assignment = "unresolved_read_source"
    return {
        "stage_labels": list(stages),
        "field_labels": list(fields),
        "branch_assignment": assignment,
        "branch_labels": explicit,
        "branch_segments": segments,
        "critical_protocol_evidence": bool({
            "amounts_concentrations", "addition_order", "time_temperature_conditions",
        }.intersection(fields)),
    }


def _stage(section: str, text: str) -> str | None:
    # Narrative sections may mention every protocol term without containing an
    # executable step.  Do not let abstracts, introductions or comparison
    # prose consume the expansion budget.
    labels = protocol_stage_labels(section, text)
    return labels[0] if labels else None


def expand_protocol_evidence(
    connection,
    seed_results: Sequence[Mapping[str, Any]],
    *,
    max_total: int = 24,
    max_contexts: int = 2,
    analysis_cache=None,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Complete a recipe from the same paper context without embedding every entity.

    Retrieval finds the candidate paper; this stage restores method sections and
    adjacent protocol chunks from the same DOI/context.  It is deliberately
    deterministic and never imports conditions from an unrelated paper.
    """
    output = [dict(item) for item in seed_results[:max_total]]
    seen = {str(item.get("chunk_id") or "") for item in output}
    context_order: list[str] = []
    context_metadata: dict[str, dict[str, Any]] = {}
    role_order = {"direct_candidate": 0, "conceptual_bridge_candidate": 1, "analogical_candidate": 2}
    ordered_seeds = sorted(output, key=lambda item: role_order.get(str(item.get("evidence_role") or ""), 3))
    for item in ordered_seeds:
        context_id = str(item.get("context_id") or "")
        if context_id and context_id not in context_order:
            context_order.append(context_id)
            context_metadata[context_id] = {
                "evidence_role": item.get("evidence_role") or "direct_candidate",
                "query_provenance": list(item.get("query_provenance") or []),
            }
    context_order = context_order[:max_contexts]
    if not context_order or len(output) >= max_total:
        return output, {"applied": False, "added": 0, "contexts": context_order, "stages": {}}

    placeholders = ",".join("?" for _ in context_order)
    rows = connection.execute(
        f"""SELECT c.chunk_id, c.ordinal, c.section_path_json, c.text_clean, d.context_id
        FROM chunks c JOIN documents d ON d.document_id = c.document_id
        WHERE d.context_id IN ({placeholders}) ORDER BY d.context_id, c.ordinal""",
        context_order,
    ).fetchall()
    by_context: dict[str, list[tuple[str, int, str]]] = defaultdict(list)
    analysis_by_id: dict[str, dict[str, Any]] = {}
    for row in rows:
        chunk_id = str(row["chunk_id"])
        try:
            section_parts = json.loads(row["section_path_json"] or "[]")
            section = str(section_parts[-1]) if section_parts else ""
        except (TypeError, ValueError):
            section = str(row["section_path_json"] or "")
        text = str(row["text_clean"] or "")
        if analysis_cache is not None:
            analysis, _ = analysis_cache.protocol_analysis(
                section, text, analyze_protocol_chunk,
                analyzer_version=PROTOCOL_ANALYSIS_VERSION,
                source_locator=chunk_id,
            )
        else:
            analysis = analyze_protocol_chunk(section, text)
        if analysis["stage_labels"]:
            analysis_by_id[chunk_id] = analysis
            by_context[str(row["context_id"])].append((chunk_id, int(row["ordinal"]), analysis["stage_labels"][0]))

    candidate_ids: list[str] = []
    # Round-robin stages prevents a long reagent list from crowding out growth,
    # washing, acceptance criteria, or troubleshooting.
    for context_id in context_order:
        candidates = by_context.get(context_id, [])
        buckets: dict[str, list[tuple[str, int]]] = defaultdict(list)
        for chunk_id, ordinal, stage in candidates:
            if chunk_id not in seen:
                buckets[stage].append((chunk_id, ordinal))
        while any(buckets.values()) and len(output) + len(candidate_ids) < max_total:
            for stage, _ in _PROTOCOL_STAGES:
                if buckets[stage] and len(output) + len(candidate_ids) < max_total:
                    chunk_id, _ = buckets[stage].pop(0)
                    candidate_ids.append(chunk_id)

    expanded_hits = _make_hits(connection, candidate_ids, [], [], [])
    for hit in expanded_hits:
        item = hit.to_dict()
        item["retrieval_hop"] = "document_context_expansion"
        analysis = analysis_by_id.get(hit.chunk_id, {})
        item["expansion_stage"] = (analysis.get("stage_labels") or [None])[0]
        item["expansion_stages"] = list(analysis.get("stage_labels") or [])
        item["protocol_fields"] = list(analysis.get("field_labels") or [])
        item["branch_assignment"] = analysis.get("branch_assignment", "unresolved_read_source")
        item["source_branch_labels"] = list(analysis.get("branch_labels") or [])
        item["source_branch_segments"] = list(analysis.get("branch_segments") or [])
        item["critical_protocol_evidence"] = bool(analysis.get("critical_protocol_evidence"))
        metadata = context_metadata.get(str(hit.context_id), {})
        item["evidence_role"] = metadata.get("evidence_role", "direct_candidate")
        item["query_provenance"] = metadata.get("query_provenance", [])
        item["selection_reason"] = "与候选文献具有相同 context/DOI，用于补全实验协议阶段"
        output.append(item)
    counts: dict[str, int] = defaultdict(int)
    for item in output:
        stages = item.get("expansion_stages") or analysis_by_id.get(str(item.get("chunk_id") or ""), {}).get("stage_labels") or []
        for stage in stages:
            counts[str(stage)] += 1
    return output, {
        "applied": bool(expanded_hits), "added": len(expanded_hits),
        "contexts": context_order, "stages": dict(counts),
        "policy": "same_context_protocol_stage_round_robin",
    }
