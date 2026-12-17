from __future__ import annotations

import itertools
import re
from dataclasses import dataclass

from .models import AbstractSegment, ChildChunk, ParentChunk, ParsedDocument, TextUnit
from .text import cosine, estimate_tokens, hashing_embedding, split_sentences, stable_id


ROLE_ORDER = ["background", "objective", "method", "result", "mechanism", "conclusion", "other"]
ROLE_PATTERNS: dict[str, list[str]] = {
    "background": [r"\bhowever\b", r"\bremains?\b", r"\bchallenge\b", r"\bimportant\b", r"\bwidely\b"],
    "objective": [r"\bhere(?:in)?[, ]", r"\bwe (?:aim|seek|investigate|report|present|develop|propose)\b", r"\bthis (?:work|study)\b"],
    "method": [r"\bwe (?:synthesi[sz]ed|prepared|measured|used|employed|fabricated|calculated)\b", r"\busing\b", r"\bmethod\b"],
    "result": [r"\bwe (?:find|found|show|demonstrate|observe|observed|reveal)\b", r"\bresults?\b", r"\bexhibited\b", r"\breached\b"],
    "mechanism": [r"\battribut(?:e|ed)\b", r"\bdue to\b", r"\baris(?:e|es|ing) from\b", r"\bindicat(?:e|es|ed)\b", r"\bmechanism\b", r"\bsuggest(?:s|ed)?\b"],
    "conclusion": [r"\bin conclusion\b", r"\boverall\b", r"\bthese findings\b", r"\bprovide(?:s|d)?\b", r"\benable(?:s|d)?\b", r"\bpotential\b"],
}

ANAPHORA_RE = re.compile(
    r"^\s*(?:this|these|those|such|it|they|the former|the latter|this behavior|this result|this effect|these results)\b",
    re.I,
)
FIGURE_RE = re.compile(r"\b(?:Fig(?:ure)?|Table|Scheme)\s*\.?\s*[A-Z]?\d+[A-Za-z]?\b", re.I)
NUMBER_RE = re.compile(r"(?P<value>[+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)\s*(?P<unit>nm|µm|μm|mm|cm|mM|µM|μM|mol\s*L[−-]?1|°C|K|eV|%|s|min|h)?")


@dataclass
class ChunkingConfig:
    parent_target_tokens: int = 1400
    parent_max_tokens: int = 2200
    child_target_tokens: int = 340
    child_min_tokens: int = 120
    child_max_tokens: int = 500
    fixed_overlap_tokens: int = 80


@dataclass
class SentenceRecord:
    raw: str
    clean: str
    unit_order: int
    page: int | None
    paragraph_start: bool
    role: str = "other"
    role_scores: dict[str, float] | None = None


def label_abstract(abstract: str) -> list[AbstractSegment]:
    sentences = split_sentences(abstract)
    output: list[AbstractSegment] = []
    for index, sentence in enumerate(sentences):
        scores = {role: 0 for role in ROLE_PATTERNS}
        lower = sentence.lower()
        for role, patterns in ROLE_PATTERNS.items():
            scores[role] = sum(bool(re.search(pattern, lower, re.I)) for pattern in patterns)
        best = max(scores, key=scores.get) if scores else "other"
        if scores.get(best, 0) == 0:
            if index == 0:
                best = "background"
            elif index == len(sentences) - 1:
                best = "conclusion"
            else:
                best = "other"
        output.append(AbstractSegment(role=best, text=sentence, sentence_index=index))
    return output


def _role_anchors(segments: list[AbstractSegment], document: ParsedDocument) -> dict[str, str]:
    anchors: dict[str, list[str]] = {role: [] for role in ROLE_ORDER}
    for segment in segments:
        anchors.setdefault(segment.role, []).append(segment.text)
    if not segments:
        anchors["other"].append(document.title)
    return {role: " ".join(values) for role, values in anchors.items() if values}


def _score_role(text: str, anchors: dict[str, str]) -> tuple[str, dict[str, float]]:
    vector = hashing_embedding(text)
    scores = {role: round(cosine(vector, hashing_embedding(anchor)), 5) for role, anchor in anchors.items()}
    role = max(scores, key=scores.get) if scores else "other"
    if scores and scores[role] <= 0:
        role = "other"
    return role, scores


def _content_units(document: ParsedDocument) -> list[TextUnit]:
    return [unit for unit in document.units if unit.kind in {"paragraph", "caption", "table", "formula"} and unit.clean_text]


def build_parents(document: ParsedDocument, version: str, config: ChunkingConfig) -> list[ParentChunk]:
    content = _content_units(document)
    parents: list[ParentChunk] = []
    for section_path, group_iter in itertools.groupby(content, key=lambda unit: tuple(unit.section_path)):
        group = list(group_iter)
        batch: list[TextUnit] = []
        batch_tokens = 0

        def flush() -> None:
            nonlocal batch, batch_tokens
            if not batch:
                return
            raw = "\n\n".join(unit.raw_text for unit in batch)
            clean = "\n\n".join(unit.clean_text for unit in batch)
            parent_id = "p_" + stable_id(document.document_id, version, str(batch[0].order), str(batch[-1].order))
            pages = [unit.page for unit in batch if unit.page is not None]
            parents.append(ParentChunk(
                parent_id=parent_id, document_id=document.document_id, version=version,
                section_path=list(section_path), text_raw=raw, text_clean=clean,
                token_count=estimate_tokens(clean), page_start=min(pages) if pages else None,
                page_end=max(pages) if pages else None, source_unit_start=batch[0].order,
                source_unit_end=batch[-1].order,
            ))
            batch = []
            batch_tokens = 0

        for unit in group:
            unit_tokens = estimate_tokens(unit.clean_text)
            if batch and batch_tokens + unit_tokens > config.parent_max_tokens:
                flush()
            batch.append(unit)
            batch_tokens += unit_tokens
            if batch_tokens >= config.parent_target_tokens and unit.kind == "caption":
                flush()
        flush()
    return parents


def _records_for_parent(document: ParsedDocument, parent: ParentChunk, anchors: dict[str, str]) -> list[SentenceRecord]:
    records: list[SentenceRecord] = []
    by_order = {unit.order: unit for unit in document.units}
    for order in range(parent.source_unit_start, parent.source_unit_end + 1):
        unit = by_order.get(order)
        if unit is None or unit.kind not in {"paragraph", "caption", "table", "formula"} or not unit.clean_text:
            continue
        raw_sentences = split_sentences(unit.raw_text)
        clean_sentences = split_sentences(unit.clean_text)
        count = max(len(raw_sentences), len(clean_sentences))
        for index in range(count):
            raw = raw_sentences[index] if index < len(raw_sentences) else clean_sentences[index]
            clean = clean_sentences[index] if index < len(clean_sentences) else raw_sentences[index]
            role, scores = _score_role(clean, anchors)
            records.append(SentenceRecord(
                raw=raw, clean=clean, unit_order=order, page=unit.page,
                paragraph_start=index == 0, role=role, role_scores=scores,
            ))
    return records


def _fixed_groups(records: list[SentenceRecord], config: ChunkingConfig) -> list[list[SentenceRecord]]:
    groups: list[list[SentenceRecord]] = []
    start = 0
    while start < len(records):
        total = 0
        end = start
        while end < len(records):
            size = estimate_tokens(records[end].clean)
            if end > start and total + size > config.child_max_tokens:
                break
            total += size
            end += 1
            if total >= config.child_target_tokens:
                break
        groups.append(records[start:end])
        if end >= len(records):
            break
        overlap = 0
        new_start = end
        while new_start > start and overlap < config.fixed_overlap_tokens:
            new_start -= 1
            overlap += estimate_tokens(records[new_start].clean)
        start = max(start + 1, new_start)
    return [group for group in groups if group]


def _adaptive_groups(records: list[SentenceRecord], config: ChunkingConfig, abstract_guided: bool) -> list[list[SentenceRecord]]:
    groups: list[list[SentenceRecord]] = []
    current: list[SentenceRecord] = []
    current_tokens = 0
    for record in records:
        size = estimate_tokens(record.clean)
        previous = current[-1] if current else None
        role_change = previous is not None and previous.role != record.role and record.role != "other"
        semantic_drop = False
        if abstract_guided and previous is not None:
            semantic_drop = cosine(hashing_embedding(previous.clean), hashing_embedding(record.clean)) < 0.04
        natural_boundary = record.paragraph_start and bool(current)
        must_split = bool(current) and current_tokens + size > config.child_max_tokens
        may_split = (
            current_tokens >= config.child_min_tokens
            and (natural_boundary or (abstract_guided and role_change) or semantic_drop)
            and current_tokens >= int(config.child_target_tokens * 0.72)
        )
        if must_split or may_split:
            groups.append(current)
            current = []
            current_tokens = 0
        current.append(record)
        current_tokens += size
    if current:
        if groups and current_tokens < config.child_min_tokens:
            groups[-1].extend(current)
        else:
            groups.append(current)
    return groups


def _dominant_role(records: list[SentenceRecord]) -> tuple[str, dict[str, float]]:
    combined: dict[str, list[float]] = {}
    for record in records:
        for role, score in (record.role_scores or {}).items():
            combined.setdefault(role, []).append(float(score))
    averages = {role: round(sum(values) / len(values), 5) for role, values in combined.items() if values}
    role = max(averages, key=averages.get) if averages else "other"
    return role, averages


def _to_child(
    document: ParsedDocument,
    parent: ParentChunk,
    records: list[SentenceRecord],
    version: str,
    ordinal: int,
) -> ChildChunk:
    raw = " ".join(record.raw for record in records).strip()
    clean = " ".join(record.clean for record in records).strip()
    role, scores = _dominant_role(records)
    section = " > ".join(parent.section_path) if parent.section_path else "Unsectioned"
    embedding_text = f"Title: {document.title}\nSection: {section}\nRole: {role}\nPassage: {clean}"
    pages = [record.page for record in records if record.page is not None]
    numbers = [match.groupdict(default="") for match in NUMBER_RE.finditer(clean)]
    return ChildChunk(
        child_id="c_" + stable_id(parent.parent_id, version, str(ordinal), clean),
        parent_id=parent.parent_id, document_id=document.document_id, version=version,
        ordinal=ordinal, section_path=list(parent.section_path), text_raw=raw,
        text_clean=clean, text_for_embedding=embedding_text, token_count=estimate_tokens(clean),
        page_start=min(pages) if pages else parent.page_start,
        page_end=max(pages) if pages else parent.page_end,
        abstract_role=role, role_scores=scores, has_anaphora=bool(ANAPHORA_RE.match(clean)),
        figure_refs=sorted(set(FIGURE_RE.findall(clean))), numbers=numbers,
    )


def build_chunks(
    document: ParsedDocument,
    strategy: str,
    config: ChunkingConfig | None = None,
) -> tuple[list[ParentChunk], list[ChildChunk], list[AbstractSegment]]:
    cfg = config or ChunkingConfig()
    if strategy not in {"fixed", "structure", "abstract_guided"}:
        raise ValueError(f"Unknown chunking strategy: {strategy}")
    version = f"{strategy}-v1"
    abstract_segments = label_abstract(document.abstract)
    anchors = _role_anchors(abstract_segments, document)
    parents = build_parents(document, version, cfg)
    children: list[ChildChunk] = []
    for parent in parents:
        records = _records_for_parent(document, parent, anchors)
        if strategy == "fixed":
            groups = _fixed_groups(records, cfg)
        else:
            groups = _adaptive_groups(records, cfg, abstract_guided=strategy == "abstract_guided")
        local_children = [_to_child(document, parent, group, version, index) for index, group in enumerate(groups)]
        for index, child in enumerate(local_children):
            child.previous_child_id = local_children[index - 1].child_id if index else None
            child.next_child_id = local_children[index + 1].child_id if index + 1 < len(local_children) else None
        children.extend(local_children)
    return parents, children, abstract_segments

