"""Isolated, auditable chunking strategies for A/B/C comparison.

The production stage-one artifacts are inputs only.  This module never rewrites
them and emits retrieval-compatible dictionaries into a separate experiment
directory.
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np

from .retrieval_store import build_embedding_text
from .text import protected_scientific_spans


def _stable(*parts: object, length: int = 20) -> str:
    value = "\x1f".join(str(part) for part in parts).encode("utf-8", errors="strict")
    return hashlib.sha256(value).hexdigest()[:length]


def normalized_join(parts: Iterable[str]) -> str:
    return " ".join(str(part).strip() for part in parts if str(part).strip())


@dataclass(frozen=True)
class DocumentMeta:
    document_id: str
    title: str
    doi: str
    context_id: str
    document_role: str
    context_title: str
    stage1_folder: str


@dataclass
class AtomicUnit:
    atom_id: str
    sentence_id: str
    ordinal: int
    part_index: int
    text_clean: str
    text_raw: str
    unit_order: int
    paragraph_index: int
    page: int | None
    section_path: list[str]
    dominant_function: str = "other"
    objects: dict = field(default_factory=dict)
    source_segment: int = 0

    @property
    def source_key(self) -> str:
        return f"{self.ordinal}:{self.part_index}"


@dataclass
class BoundaryScore:
    left_atom_id: str
    right_atom_id: str
    distance: float
    section_path: list[str]


@dataclass
class ChunkingConfig:
    target_tokens: int = 320
    min_tokens: int = 160
    nominal_max_tokens: int = 448
    adjustment_tokens: int = 64
    breakpoint_percentile: float = 90.0
    minimum_local_boundaries: int = 20

    def validate(self) -> None:
        if not 0 < self.min_tokens < self.target_tokens <= self.nominal_max_tokens:
            raise ValueError("Expected 0 < min_tokens < target_tokens <= nominal_max_tokens")
        if self.adjustment_tokens < 0:
            raise ValueError("adjustment_tokens cannot be negative")
        if not 50 <= self.breakpoint_percentile <= 99:
            raise ValueError("breakpoint_percentile must be between 50 and 99")


@dataclass(frozen=True)
class MultisignalWeights:
    """Auditable A2 boundary weights matching the production A defaults."""

    semantic: float = 0.30
    function: float = 0.25
    paragraph: float = 0.15
    heading: float = 0.20
    objects: float = 0.10

    def validate(self) -> None:
        values = (self.semantic, self.function, self.paragraph, self.heading, self.objects)
        if any(value < 0 for value in values) or sum(values) <= 0:
            raise ValueError("A2 multisignal weights must be non-negative with a positive sum")


def _object_change(left: AtomicUnit, right: AtomicUnit) -> float:
    left_values = {
        f"{category}:{str(value).casefold()}"
        for category, values in left.objects.items() for value in values
    }
    right_values = {
        f"{category}:{str(value).casefold()}"
        for category, values in right.objects.items() for value in values
    }
    union = left_values | right_values
    return 1.0 - len(left_values & right_values) / len(union) if union else 0.0


def multisignal_boundary_scores(
    units: Sequence[AtomicUnit],
    semantic_scores: Sequence[BoundaryScore],
    *,
    semantic_scale: float,
    weights: MultisignalWeights = MultisignalWeights(),
) -> list[dict]:
    """Combine BGE distance with function, paragraph, heading and object changes."""
    weights.validate()
    by_pair = {
        (score.left_atom_id, score.right_atom_id): score.distance
        for score in semantic_scores
    }
    denominator = max(float(semantic_scale), 1e-9)
    output = []
    for left, right in zip(units, units[1:]):
        raw_semantic = by_pair.get((left.atom_id, right.atom_id))
        if raw_semantic is None:
            continue
        semantic = min(1.0, max(0.0, float(raw_semantic) / denominator))
        function = float(
            left.dominant_function != right.dominant_function
            and not (left.dominant_function == right.dominant_function == "other")
        )
        paragraph = float(left.paragraph_index != right.paragraph_index)
        heading = float(
            left.section_path != right.section_path or left.source_segment != right.source_segment
        )
        objects = _object_change(left, right)
        total = (
            weights.semantic * semantic + weights.function * function
            + weights.paragraph * paragraph + weights.heading * heading
            + weights.objects * objects
        )
        output.append({
            "left_atom_id": left.atom_id, "right_atom_id": right.atom_id,
            "semantic_raw": float(raw_semantic), "semantic_normalized": semantic,
            "function_change": function, "paragraph_boundary": paragraph,
            "heading_change": heading, "object_change": objects,
            "total_score": total,
        })
    return output


@dataclass
class CapacityGuard:
    embedding_tokenizer: object
    reranker_tokenizer: object
    max_query_tokens: int
    embedding_limit: int = 512
    reranker_limit: int = 512
    _text_token_cache: dict[str, int] = field(default_factory=dict, repr=False)
    _section_budget_cache: dict[tuple, int] = field(default_factory=dict, repr=False)

    @staticmethod
    def _count(tokenizer, text: str, *, special: bool) -> int:
        return len(tokenizer.encode(text, add_special_tokens=special, truncation=False))

    def text_tokens(self, text: str) -> int:
        if text not in self._text_token_cache:
            self._text_token_cache[text] = self._count(self.embedding_tokenizer, text, special=False)
        return self._text_token_cache[text]

    def safe_text_budget(self, meta: DocumentMeta, section_path: Sequence[str]) -> int:
        key = (meta.document_id, tuple(section_path))
        if key not in self._section_budget_cache:
            embedding_prefix = build_embedding_text(
                meta.title, list(section_path), "", doi=meta.doi,
                document_role=meta.document_role, context_title=meta.context_title,
            )
            embedding_prefix_tokens = self._count(
                self.embedding_tokenizer, embedding_prefix, special=True,
            )
            reranker_prefix = self.reranker_passage(meta, section_path, "")
            reranker_prefix_tokens = self._count(
                self.reranker_tokenizer, reranker_prefix, special=False,
            )
            # Four tokens are kept as a conservative allowance for tokenizer
            # boundary effects between the fixed metadata prefix and passage.
            embedding_budget = self.embedding_limit - embedding_prefix_tokens - 4
            reranker_budget = (
                self.reranker_limit - self.max_query_tokens
                - reranker_prefix_tokens - 3 - 4
            )
            self._section_budget_cache[key] = max(1, min(embedding_budget, reranker_budget))
        return self._section_budget_cache[key]

    def embedding_tokens(self, meta: DocumentMeta, text: str) -> int:
        payload = build_embedding_text(
            meta.title, meta_section(text, meta=None)[0], text,
            doi=meta.doi, document_role=meta.document_role,
            context_title=meta.context_title,
        )
        return self._count(self.embedding_tokenizer, payload, special=True)

    def reranker_passage(self, meta: DocumentMeta, section_path: Sequence[str], text: str) -> str:
        return (
            f"Context title: {meta.context_title}\nDOI: {meta.doi or 'unknown'}\n"
            f"Source role: {meta.document_role}\nDocument title: {meta.title}\n"
            f"Section: {' > '.join(section_path) or 'Unsectioned'}\nPassage: {text}"
        )

    def fits(self, meta: DocumentMeta, section_path: Sequence[str], text: str) -> tuple[bool, dict]:
        embedding_text = build_embedding_text(
            meta.title, list(section_path), text, doi=meta.doi,
            document_role=meta.document_role, context_title=meta.context_title,
        )
        embedding_tokens = self._count(self.embedding_tokenizer, embedding_text, special=True)
        passage = self.reranker_passage(meta, section_path, text)
        passage_tokens = self._count(self.reranker_tokenizer, passage, special=False)
        reranker_pair_tokens = self.max_query_tokens + passage_tokens + 3
        details = {
            "text_tokens": self.text_tokens(text),
            "embedding_tokens": embedding_tokens,
            "reranker_pair_tokens_upper_bound": reranker_pair_tokens,
        }
        return (
            details["text_tokens"] <= 10**7
            and embedding_tokens <= self.embedding_limit
            and reranker_pair_tokens <= self.reranker_limit,
            details,
        )


def meta_section(text: str, meta=None) -> tuple[list[str], str]:
    """Compatibility helper kept deliberately trivial for auditable tests."""
    del meta
    return [], text


def load_units(stage1_folder: str | Path) -> list[AtomicUnit]:
    path = Path(stage1_folder) / "04_sentences.json"
    rows = json.loads(path.read_text(encoding="utf-8"))
    units: list[AtomicUnit] = []
    for row in rows:
        clean = str(row.get("clean_text") or "").strip()
        if not clean:
            continue
        raw = str(row.get("raw_text") or clean).strip()
        ordinal = int(row["ordinal"])
        sentence_id = str(row.get("sentence_id") or f"s_{ordinal}")
        units.append(AtomicUnit(
            atom_id=f"{sentence_id}:0", sentence_id=sentence_id,
            ordinal=ordinal, part_index=0, text_clean=clean, text_raw=raw,
            unit_order=int(row.get("unit_order", ordinal)),
            paragraph_index=int(row.get("paragraph_index", ordinal)),
            page=row.get("page"), section_path=list(row.get("section_path") or []),
            dominant_function=str(row.get("dominant_function") or "other"),
            objects=dict(row.get("objects") or {}),
        ))
    for previous, current in zip(units, units[1:]):
        if current.ordinal <= previous.ordinal:
            raise ValueError(f"Sentence ordinals are not strictly increasing in {path}")
    return units


def _safe_positions(text: str) -> list[int]:
    protected = protected_scientific_spans(text)
    positions = []
    for match in re.finditer(r"(?:</(?:tr|td|th)\s*>|[\s,;:，；：])", text, re.I):
        position = match.end()
        if 0 < position < len(text) and not any(left < position < right for left, right in protected):
            positions.append(position)
    return sorted(set(positions))


def split_unit_to_capacity(unit: AtomicUnit, meta: DocumentMeta, guard: CapacityGuard) -> tuple[list[AtomicUnit], list[dict]]:
    fits, details = guard.fits(meta, unit.section_path, unit.text_clean)
    if fits:
        return [unit], []
    remaining_clean = unit.text_clean
    remaining_raw = unit.text_raw
    output: list[AtomicUnit] = []
    exceptions: list[dict] = []
    while remaining_clean:
        whole_fits, whole_details = guard.fits(meta, unit.section_path, remaining_clean)
        if whole_fits:
            part_clean = remaining_clean
            split_at = len(remaining_clean)
        else:
            candidates = _safe_positions(remaining_clean)
            valid = []
            for position in candidates:
                prefix = remaining_clean[:position].strip()
                if prefix and guard.fits(meta, unit.section_path, prefix)[0]:
                    valid.append(position)
            if not valid:
                exceptions.append({
                    "document_id": meta.document_id, "sentence_id": unit.sentence_id,
                    "ordinal": unit.ordinal, "part_index": len(output),
                    "atom_id": f"{unit.sentence_id}:{len(output)}",
                    "reason": "unsplittable_over_capacity",
                    **whole_details,
                })
                # Preserve the source verbatim; downstream validation will reject
                # this run rather than silently truncate or delete it.
                part_clean = remaining_clean
                split_at = len(remaining_clean)
            else:
                split_at = max(valid)
                part_clean = remaining_clean[:split_at].strip()
        raw_split = split_at
        if remaining_raw != remaining_clean:
            # Exact raw/clean alignment is not guaranteed by historical parsing.
            # Keep raw equal to clean for a truthful normalized-source mapping.
            part_raw = part_clean
        else:
            part_raw = remaining_raw[:raw_split].strip()
        part_index = len(output)
        output.append(AtomicUnit(
            atom_id=f"{unit.sentence_id}:{part_index}", sentence_id=unit.sentence_id,
            ordinal=unit.ordinal, part_index=part_index, text_clean=part_clean,
            text_raw=part_raw, unit_order=unit.unit_order,
            paragraph_index=unit.paragraph_index, page=unit.page,
            section_path=list(unit.section_path), dominant_function=unit.dominant_function,
            objects=dict(unit.objects),
        ))
        remaining_clean = remaining_clean[split_at:].strip()
        remaining_raw = remaining_raw[raw_split:].strip() if remaining_raw == unit.text_clean else remaining_clean
        if split_at <= 0:
            raise RuntimeError("Capacity splitter did not advance")
    reconstructed = normalized_join(part.text_clean for part in output)
    # Chunk serialization inserts one separator between atomic parts.  Dense
    # MinerU tables sometimes have no whitespace between closing/opening tags,
    # so compare all non-whitespace characters here and preserve the inserted
    # normalization explicitly in the atom sequence.
    compact = lambda value: re.sub(r"\s+", "", value)
    if compact(reconstructed) != compact(unit.text_clean):
        raise ValueError(f"Capacity split changed normalized text for {unit.atom_id}")
    return output, exceptions


def normalize_units_for_capacity(
    units: Sequence[AtomicUnit], meta: DocumentMeta, guard: CapacityGuard,
) -> tuple[list[AtomicUnit], list[dict]]:
    output: list[AtomicUnit] = []
    exceptions: list[dict] = []
    for unit in units:
        parts, issues = split_unit_to_capacity(unit, meta, guard)
        output.extend(parts)
        exceptions.extend(issues)
    return output, exceptions


def boundary_contexts(units: Sequence[AtomicUnit], window: int = 2) -> tuple[list[str], list[tuple[int, int]]]:
    texts: list[str] = []
    boundaries: list[tuple[int, int]] = []
    for index in range(len(units) - 1):
        if (units[index].section_path != units[index + 1].section_path
                or units[index].source_segment != units[index + 1].source_segment):
            continue
        left_start = max(0, index - window + 1)
        right_end = min(len(units), index + 1 + window)
        left = normalized_join(unit.text_clean for unit in units[left_start:index + 1])
        right = normalized_join(unit.text_clean for unit in units[index + 1:right_end])
        texts.extend((left, right))
        boundaries.append((index, index + 1))
    return texts, boundaries


def score_semantic_boundaries(
    units: Sequence[AtomicUnit], vectors: np.ndarray,
    boundaries: Sequence[tuple[int, int]],
) -> list[BoundaryScore]:
    if len(vectors) != 2 * len(boundaries):
        raise ValueError("Expected two semantic vectors per boundary")
    output: list[BoundaryScore] = []
    for pair_index, (left_index, right_index) in enumerate(boundaries):
        left_vector = np.asarray(vectors[2 * pair_index], dtype=np.float32)
        right_vector = np.asarray(vectors[2 * pair_index + 1], dtype=np.float32)
        denominator = float(np.linalg.norm(left_vector) * np.linalg.norm(right_vector))
        similarity = float(np.dot(left_vector, right_vector) / denominator) if denominator else 0.0
        distance = max(0.0, min(2.0, 1.0 - similarity))
        output.append(BoundaryScore(
            left_atom_id=units[left_index].atom_id,
            right_atom_id=units[right_index].atom_id,
            distance=distance, section_path=list(units[left_index].section_path),
        ))
    return output


def percentile(values: Sequence[float], q: float, default: float = 1.0) -> float:
    if not values:
        return default
    return float(np.percentile(np.asarray(values, dtype=np.float64), q))


def _section_ranges(units: Sequence[AtomicUnit]) -> list[tuple[int, int]]:
    if not units:
        return []
    ranges = []
    start = 0
    for index in range(1, len(units)):
        if (units[index].section_path != units[index - 1].section_path
                or units[index].source_segment != units[index - 1].source_segment):
            ranges.append((start, index))
            start = index
    ranges.append((start, len(units)))
    return ranges


def _candidate_endpoints(
    units: Sequence[AtomicUnit], start: int, end: int, meta: DocumentMeta,
    guard: CapacityGuard, config: ChunkingConfig,
) -> list[dict]:
    candidates: list[dict] = []
    running_tokens = 0
    remaining_total = sum(guard.text_tokens(unit.text_clean) for unit in units[start:end])
    safe_budget = min(config.nominal_max_tokens, guard.safe_text_budget(meta, units[start].section_path))
    for stop in range(start + 1, end + 1):
        running_tokens += guard.text_tokens(units[stop - 1].text_clean)
        if running_tokens > safe_budget:
            break
        remainder_tokens = remaining_total - running_tokens
        candidates.append({
            "stop": stop, "text_tokens": running_tokens,
            "details": {"estimated_from_atomic_tokens": True},
            "remainder_tokens": remainder_tokens,
        })
    return candidates


def _choose_fixed(candidates: Sequence[dict], config: ChunkingConfig) -> dict:
    viable = [item for item in candidates if item["text_tokens"] >= config.min_tokens]
    pool = viable or list(candidates)
    return min(pool, key=lambda item: (abs(item["text_tokens"] - config.target_tokens), item["stop"]))


def _avoid_short_tail(
    chosen: dict, candidates: Sequence[dict], config: ChunkingConfig,
) -> tuple[dict, str | None]:
    remainder = chosen["remainder_tokens"]
    if remainder == 0 or remainder >= config.min_tokens:
        return chosen, None
    whole = [item for item in candidates if item["remainder_tokens"] == 0]
    if whole:
        return whole[-1], "consume_short_tail"
    balanced = [item for item in candidates if item["remainder_tokens"] >= config.min_tokens]
    if balanced:
        return min(balanced, key=lambda item: (abs(item["text_tokens"] - config.target_tokens), item["stop"])), "rebalance_short_tail"
    return chosen, "unavoidable_short_tail"


def _chunk_from_group(
    meta: DocumentMeta, group: Sequence[AtomicUnit], ordinal: int,
    strategy: str, start_reason: str, end_reason: str, guard: CapacityGuard,
) -> dict:
    text_clean = normalized_join(unit.text_clean for unit in group)
    text_raw = normalized_join(unit.text_raw for unit in group)
    fits, token_details = guard.fits(meta, group[0].section_path, text_clean)
    spans = []
    cursor = 0
    for unit in group:
        if spans:
            cursor += 1
        start = cursor
        cursor += len(unit.text_clean)
        spans.append({
            "atom_id": unit.atom_id, "sentence_id": unit.sentence_id,
            "sentence_ordinal": unit.ordinal, "part_index": unit.part_index,
            "unit_order": unit.unit_order, "page": unit.page,
            "clean_start": start, "clean_end": cursor,
            "clean_text": unit.text_clean,
        })
    pages = [unit.page for unit in group if unit.page is not None]
    chunk_id = "exp_" + _stable(strategy, meta.document_id, ordinal, text_clean)
    return {
        "chunk_id": chunk_id, "document_id": meta.document_id, "ordinal": ordinal,
        "sentence_start": group[0].ordinal, "sentence_end": group[-1].ordinal,
        "source_unit_start": min(unit.unit_order for unit in group),
        "source_unit_end": max(unit.unit_order for unit in group),
        "text_raw": text_raw, "text_clean": text_clean,
        "token_count": token_details["text_tokens"], "char_count": len(text_clean),
        "embedding_tokens": token_details["embedding_tokens"],
        "reranker_pair_tokens_upper_bound": token_details["reranker_pair_tokens_upper_bound"],
        "capacity_valid": fits,
        "page_start": min(pages) if pages else None,
        "page_end": max(pages) if pages else None,
        "section_path": list(group[0].section_path),
        "dominant_functions": list(dict.fromkeys(unit.dominant_function for unit in group))[:3],
        "boundary_objects": {}, "start_reason": start_reason,
        "end_reason": end_reason, "previous_chunk_id": None, "next_chunk_id": None,
        "sentence_spans": spans, "strategy": strategy,
    }


def chunk_units(
    units: Sequence[AtomicUnit], meta: DocumentMeta, guard: CapacityGuard,
    config: ChunkingConfig, strategy: str,
    boundary_scores: Sequence[BoundaryScore] = (), global_threshold: float = 1.0,
) -> tuple[list[dict], list[dict]]:
    if strategy not in {"fixed", "fixed_semantic"}:
        raise ValueError("strategy must be fixed or fixed_semantic")
    config.validate()
    score_by_pair = {
        (score.left_atom_id, score.right_atom_id): score.distance for score in boundary_scores
    }
    document_distances = [score.distance for score in boundary_scores]
    threshold = (
        percentile(document_distances, config.breakpoint_percentile, global_threshold)
        if len(document_distances) >= config.minimum_local_boundaries else global_threshold
    )
    chunks: list[dict] = []
    decisions: list[dict] = []
    for section_start, section_end in _section_ranges(units):
        cursor = section_start
        while cursor < section_end:
            candidates = _candidate_endpoints(units, cursor, section_end, meta, guard, config)
            if not candidates:
                # This can only be an explicitly retained unsplittable atom.
                candidates = [{
                    "stop": cursor + 1,
                    "text_tokens": guard.text_tokens(units[cursor].text_clean),
                    "details": guard.fits(meta, units[cursor].section_path, units[cursor].text_clean)[1],
                    "remainder_tokens": guard.text_tokens(normalized_join(
                        unit.text_clean for unit in units[cursor + 1:section_end]
                    )) if cursor + 1 < section_end else 0,
                }]
            fixed = _choose_fixed(candidates, config)
            chosen = fixed
            reason = "fixed_target"
            semantic_candidates = []
            if strategy == "fixed_semantic" and fixed["stop"] < section_end:
                for item in candidates:
                    stop = item["stop"]
                    if stop >= section_end:
                        continue
                    if abs(item["text_tokens"] - fixed["text_tokens"]) > config.adjustment_tokens:
                        continue
                    distance = score_by_pair.get((units[stop - 1].atom_id, units[stop].atom_id))
                    if distance is None:
                        continue
                    semantic_candidates.append({**item, "distance": distance})
                above = [item for item in semantic_candidates if item["distance"] > threshold]
                if above:
                    chosen = min(
                        above,
                        key=lambda item: (-item["distance"], abs(item["text_tokens"] - config.target_tokens), item["stop"]),
                    )
                    reason = "semantic_breakpoint"
            chosen, tail_reason = _avoid_short_tail(chosen, candidates, config)
            if tail_reason:
                reason = f"{reason}+{tail_reason}"
            stop = int(chosen["stop"])
            group = units[cursor:stop]
            chunks.append(_chunk_from_group(
                meta, group, len(chunks), strategy,
                "document_or_section_start" if cursor == section_start else "previous_boundary",
                "section_boundary" if stop == section_end else reason, guard,
            ))
            decisions.append({
                "document_id": meta.document_id, "strategy": strategy,
                "section_path": list(group[0].section_path),
                "start_atom_id": group[0].atom_id, "fixed_stop": fixed["stop"],
                "fixed_tokens": fixed["text_tokens"], "chosen_stop": stop,
                "chosen_tokens": chosen["text_tokens"], "reason": reason,
                "threshold": threshold, "semantic_candidates": [
                    {"stop": item["stop"], "tokens": item["text_tokens"], "distance": item["distance"]}
                    for item in semantic_candidates
                ],
            })
            if stop <= cursor:
                raise RuntimeError("Chunker did not advance")
            cursor = stop
    _link_chunks(chunks)
    return chunks, decisions


def chunk_units_a2(
    units: Sequence[AtomicUnit], meta: DocumentMeta, guard: CapacityGuard,
    config: ChunkingConfig, semantic_scores: Sequence[BoundaryScore],
    *, semantic_scale: float, boundary_threshold: float = 0.48,
    weights: MultisignalWeights = MultisignalWeights(),
) -> tuple[list[dict], list[dict]]:
    """A2: capacity-safe A boundaries with a real semantic model and A's other signals.

    A candidate boundary may move only within ``adjustment_tokens`` of the
    capacity-matched target.  Source sections are still hard boundaries.  This
    keeps A2 comparable with the other experiment strategies while retaining
    the multi-signal boundary idea from A.
    """
    config.validate()
    if not 0 <= boundary_threshold <= 1:
        raise ValueError("boundary_threshold must be between 0 and 1")
    component_rows = multisignal_boundary_scores(
        units, semantic_scores, semantic_scale=semantic_scale, weights=weights,
    )
    score_by_pair = {
        (row["left_atom_id"], row["right_atom_id"]): row for row in component_rows
    }
    chunks: list[dict] = []
    decisions: list[dict] = []
    for section_start, section_end in _section_ranges(units):
        cursor = section_start
        while cursor < section_end:
            candidates = _candidate_endpoints(units, cursor, section_end, meta, guard, config)
            if not candidates:
                candidates = [{
                    "stop": cursor + 1,
                    "text_tokens": guard.text_tokens(units[cursor].text_clean),
                    "details": guard.fits(meta, units[cursor].section_path, units[cursor].text_clean)[1],
                    "remainder_tokens": guard.text_tokens(normalized_join(
                        unit.text_clean for unit in units[cursor + 1:section_end]
                    )) if cursor + 1 < section_end else 0,
                }]
            fixed = _choose_fixed(candidates, config)
            chosen = fixed
            reason = "a2_fixed_target"
            signal_candidates = []
            if fixed["stop"] < section_end:
                for item in candidates:
                    stop = item["stop"]
                    if stop >= section_end:
                        continue
                    if abs(item["text_tokens"] - fixed["text_tokens"]) > config.adjustment_tokens:
                        continue
                    components = score_by_pair.get((units[stop - 1].atom_id, units[stop].atom_id))
                    if components is not None:
                        signal_candidates.append({**item, **components})
                above = [item for item in signal_candidates if item["total_score"] >= boundary_threshold]
                if above:
                    chosen = min(above, key=lambda item: (
                        -item["total_score"],
                        abs(item["text_tokens"] - config.target_tokens), item["stop"],
                    ))
                    reason = "a2_multisignal_boundary"
            chosen, tail_reason = _avoid_short_tail(chosen, candidates, config)
            if tail_reason:
                reason = f"{reason}+{tail_reason}"
            stop = int(chosen["stop"])
            group = units[cursor:stop]
            chunk = _chunk_from_group(
                meta, group, len(chunks), "a2_multisignal",
                "document_or_section_start" if cursor == section_start else "previous_boundary",
                "section_boundary" if stop == section_end else reason, guard,
            )
            functions = [value for value in chunk["dominant_functions"] if value and value != "other"]
            object_terms = sorted({
                str(value) for unit in group for values in unit.objects.values() for value in values
            })[:12]
            context_parts = []
            if functions:
                context_parts.append("functions=" + ", ".join(functions))
            if object_terms:
                context_parts.append("objects=" + ", ".join(object_terms))
            chunk["retrieval_context"] = "; ".join(context_parts)
            chunks.append(chunk)
            decisions.append({
                "document_id": meta.document_id, "strategy": "a2_multisignal",
                "section_path": list(group[0].section_path),
                "start_atom_id": group[0].atom_id, "fixed_stop": fixed["stop"],
                "fixed_tokens": fixed["text_tokens"], "chosen_stop": stop,
                "chosen_tokens": chosen["text_tokens"], "reason": reason,
                "boundary_threshold": boundary_threshold,
                "signal_candidates": [{
                    key: item[key] for key in (
                        "stop", "text_tokens", "semantic_raw", "semantic_normalized",
                        "function_change", "paragraph_boundary", "heading_change",
                        "object_change", "total_score",
                    )
                } for item in signal_candidates],
            })
            if stop <= cursor:
                raise RuntimeError("A2 chunker did not advance")
            cursor = stop
    _link_chunks(chunks)
    return chunks, decisions


def controlled_existing_chunks(
    units: Sequence[AtomicUnit], live_chunks: Sequence[dict], meta: DocumentMeta,
    guard: CapacityGuard, config: ChunkingConfig,
) -> tuple[list[dict], list[dict]]:
    """Preserve live A boundaries, splitting only groups that violate common limits."""
    output: list[dict] = []
    decisions: list[dict] = []
    live_end_ordinals: set[int] = set()
    for live in live_chunks:
        ordinals = sorted({
            int(span.get("sentence_ordinal", span.get("ordinal", -1)))
            for span in live.get("sentence_spans", [])
            if span.get("sentence_ordinal", span.get("ordinal")) is not None
        })
        if not ordinals and live.get("sentence_start") is not None:
            ordinals = list(range(int(live["sentence_start"]), int(live["sentence_end"]) + 1))
        if ordinals:
            live_end_ordinals.add(max(ordinals))
    for section_start, section_end in _section_ranges(units):
        targets = []
        for index in range(section_start, section_end):
            is_last_part = index + 1 == section_end or units[index + 1].ordinal != units[index].ordinal
            if is_last_part and units[index].ordinal in live_end_ordinals:
                targets.append(index + 1)
        if not targets or targets[-1] != section_end:
            targets.append(section_end)
        cursor = section_start
        for target in targets:
            while cursor < target:
                candidates = _candidate_endpoints(units, cursor, target, meta, guard, config)
                if not candidates:
                    stop = cursor + 1
                    reason = "existing_unsplittable_exception"
                elif candidates[-1]["stop"] == target:
                    stop = target
                    reason = "existing_or_section_boundary"
                else:
                    chosen = _choose_fixed(candidates, config)
                    stop = int(chosen["stop"])
                    reason = "capacity_split_inside_existing"
                subgroup = units[cursor:stop]
                output.append(_chunk_from_group(
                    meta, subgroup, len(output), "existing_controlled", reason, reason, guard,
                ))
                decisions.append({
                    "document_id": meta.document_id,
                    "start_atom_id": subgroup[0].atom_id, "end_atom_id": subgroup[-1].atom_id,
                    "reason": reason,
                })
                cursor = stop
    for ordinal, chunk in enumerate(output):
        chunk["ordinal"] = ordinal
        chunk["chunk_id"] = "exp_" + _stable("existing_controlled", meta.document_id, ordinal, chunk["text_clean"])
    _link_chunks(output)
    return output, decisions


def _link_chunks(chunks: list[dict]) -> None:
    for index, chunk in enumerate(chunks):
        chunk["previous_chunk_id"] = chunks[index - 1]["chunk_id"] if index else None
        chunk["next_chunk_id"] = chunks[index + 1]["chunk_id"] if index + 1 < len(chunks) else None


def audit_chunks(
    original_units: Sequence[AtomicUnit], chunks: Sequence[dict], meta: DocumentMeta,
) -> dict:
    expected_atoms = [unit.atom_id for unit in original_units]
    observed_atoms = [
        str(span["atom_id"]) for chunk in chunks for span in chunk.get("sentence_spans", [])
    ]
    expected_text = normalized_join(unit.text_clean for unit in original_units)
    observed_text = normalized_join(chunk["text_clean"] for chunk in chunks)
    duplicate_atoms = sorted({atom for atom in observed_atoms if observed_atoms.count(atom) > 1})
    missing_atoms = [atom for atom in expected_atoms if atom not in observed_atoms]
    extra_atoms = [atom for atom in observed_atoms if atom not in expected_atoms]
    order_valid = observed_atoms == expected_atoms
    text_valid = observed_text == expected_text
    ids = [str(chunk["chunk_id"]) for chunk in chunks]
    link_errors = []
    for index, chunk in enumerate(chunks):
        expected_previous = ids[index - 1] if index else None
        expected_next = ids[index + 1] if index + 1 < len(ids) else None
        if chunk.get("previous_chunk_id") != expected_previous or chunk.get("next_chunk_id") != expected_next:
            link_errors.append(chunk["chunk_id"])
    capacity_failures = [chunk["chunk_id"] for chunk in chunks if not chunk.get("capacity_valid", False)]
    source_mixing = []
    for chunk in chunks:
        sections = {
            (tuple(unit.section_path), unit.source_segment) for unit in original_units
            if unit.atom_id in {span["atom_id"] for span in chunk.get("sentence_spans", [])}
        }
        if len(sections) > 1:
            source_mixing.append(chunk["chunk_id"])
    passed = not (
        missing_atoms or extra_atoms or duplicate_atoms or not order_valid or not text_valid
        or link_errors or capacity_failures or source_mixing or len(set(ids)) != len(ids)
    )
    return {
        "document_id": meta.document_id, "passed": passed,
        "expected_atom_count": len(expected_atoms), "observed_atom_count": len(observed_atoms),
        "missing_atoms": missing_atoms, "extra_atoms": extra_atoms,
        "duplicate_atoms": duplicate_atoms, "order_valid": order_valid,
        "text_valid": text_valid, "link_errors": link_errors,
        "capacity_failures": capacity_failures, "cross_section_chunks": source_mixing,
        "chunk_id_unique": len(set(ids)) == len(ids),
    }
