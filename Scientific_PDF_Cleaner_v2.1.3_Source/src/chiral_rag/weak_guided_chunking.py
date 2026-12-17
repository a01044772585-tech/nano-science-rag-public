from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

from .chunker import ROLE_ORDER, ROLE_PATTERNS, label_abstract
from .models import ParsedDocument, TextUnit
from .preprocess_models import BoundaryDecision, GuidedChunk, ScientificSentence
from .text import cosine, estimate_tokens, hashing_embedding, split_sentences, stable_id, protected_scientific_spans


DEFAULT_OBJECT_LEXICON: dict[str, list[str]] = {
    "material": [
        "gold nanoparticle", "gold nanoparticles", "gold nanorod", "gold nanorods", "gold nanosphere",
        "gold nanocube", "gold seed", "plasmonic nanoparticle", "silver nanoparticle", "nanoparticle",
        "nanorod", "nanostructure", "helicoid", "au", "ag", "silica", "graphene",
    ],
    "ligand": [
        "l-cysteine", "d-cysteine", "cysteine", "l-cys", "d-cys", "cys", "glutathione",
        "l-gsh", "d-gsh", "gsh", "peptide", "amino acid", "ctab", "thiol", "dna", "ligand",
    ],
    "method": [
        "circular dichroism", "cd spectroscopy", "cd spectra", "circularly polarized luminescence",
        "scanning electron microscopy", "transmission electron microscopy", "electron microscopy",
        "sem", "tem", "stem", "uv-vis", "extinction spectroscopy", "raman", "xrd", "xps",
        "density functional theory", "dft", "molecular dynamics", "finite-difference time-domain", "fdtd",
    ],
    "experimental_object": [
        "assembled sample", "unassembled control", "control sample", "growth solution", "seed solution",
        "supernatant", "432 helicoid i", "432 helicoid ii", "432 helicoid iii", "left-handed",
        "right-handed", "lcp", "rcp",
    ],
}


@dataclass
class BoundaryWeights:
    semantic: float = 0.30
    function: float = 0.25
    paragraph: float = 0.15
    heading: float = 0.20
    object: float = 0.10

    def validate(self) -> None:
        values = [self.semantic, self.function, self.paragraph, self.heading, self.object]
        if any(value < 0 for value in values):
            raise ValueError("Boundary weights must be non-negative")
        if sum(values) <= 0:
            raise ValueError("At least one boundary weight must be positive")


@dataclass
class WeakGuidedConfig:
    weights: BoundaryWeights = field(default_factory=BoundaryWeights)
    threshold: float = 0.48
    chunk_min_tokens: int = 160
    chunk_max_tokens: int = 520
    signature_temperature: float = 0.22
    object_jaccard_threshold: float = 0.60
    object_lexicon_path: str | None = None

    def validate(self) -> None:
        self.weights.validate()
        if not 0 <= self.threshold <= 2:
            raise ValueError("threshold must be in [0, 2]")
        if not 0 < self.chunk_min_tokens < self.chunk_max_tokens:
            raise ValueError("chunk_min_tokens must be smaller than chunk_max_tokens")

    def to_dict(self) -> dict:
        data = asdict(self)
        return data


def _softmax(values: list[float], temperature: float) -> list[float]:
    array = np.asarray(values, dtype=np.float64) / max(temperature, 1e-6)
    array -= float(array.max(initial=0))
    exp = np.exp(array)
    total = float(exp.sum())
    return (exp / total).tolist() if total else [1 / len(values)] * len(values)


def _js_divergence(left: dict[str, float], right: dict[str, float]) -> float:
    keys = sorted(set(left) | set(right))
    p = np.asarray([max(float(left.get(key, 0)), 0) for key in keys], dtype=np.float64)
    q = np.asarray([max(float(right.get(key, 0)), 0) for key in keys], dtype=np.float64)
    p = p / p.sum() if p.sum() else np.ones_like(p) / len(p)
    q = q / q.sum() if q.sum() else np.ones_like(q) / len(q)
    middle = (p + q) / 2

    def kl(a: np.ndarray, b: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * np.log2(a[mask] / b[mask])))

    return min(1.0, max(0.0, 0.5 * kl(p, middle) + 0.5 * kl(q, middle)))


def _load_lexicon(path: str | None) -> dict[str, list[str]]:
    output = {category: list(terms) for category, terms in DEFAULT_OBJECT_LEXICON.items()}
    if path:
        custom = json.loads(Path(path).read_text(encoding="utf-8"))
        for category, terms in custom.items():
            output.setdefault(category, []).extend(str(term) for term in terms)
    return {category: sorted(set(term.casefold() for term in terms), key=len, reverse=True) for category, terms in output.items()}


def _extract_objects(text: str, lexicon: dict[str, list[str]]) -> dict[str, list[str]]:
    lower = text.casefold()
    output: dict[str, list[str]] = {}
    for category, terms in lexicon.items():
        found = [term for term in terms if re.search(rf"(?<![\w-]){re.escape(term)}(?![\w-])", lower)]
        if found:
            output[category] = sorted(set(found))
    chemical = sorted(set(re.findall(r"\b(?:Au|Ag|Cu|Pt|Pd)(?:NPs?|NRs?)?\b", text)))
    if chemical:
        output.setdefault("material", []).extend(item.casefold() for item in chemical)
        output["material"] = sorted(set(output["material"]))
    return output


def _object_change(
    left: dict[str, list[str]], right: dict[str, list[str]], threshold: float,
) -> int:
    left_items = {f"{category}:{value}" for category, values in left.items() for value in values}
    right_items = {f"{category}:{value}" for category, values in right.items() for value in values}
    if not left_items or not right_items:
        return 0
    distance = 1 - len(left_items & right_items) / len(left_items | right_items)
    return int(distance >= threshold)


def _abstract_anchors(document: ParsedDocument) -> tuple[dict[str, str], list[dict]]:
    segments = label_abstract(document.abstract)
    grouped: dict[str, list[str]] = {role: [] for role in ROLE_ORDER}
    for segment in segments:
        grouped.setdefault(segment.role, []).append(segment.text)
    anchors = {role: " ".join(parts) for role, parts in grouped.items() if parts}
    return anchors, [asdict(segment) for segment in segments]


def _function_signature(
    text: str, anchors: dict[str, str], anchor_vectors: dict[str, np.ndarray], temperature: float,
) -> tuple[dict[str, float], str]:
    roles = [role for role in ROLE_ORDER if role != "other"]
    if not anchors:
        uniform = {role: round(1 / len(roles), 6) for role in roles}
        return uniform, "other"
    vector = hashing_embedding(text)
    lower = text.casefold()
    raw_scores: list[float] = []
    for role in roles:
        similarity = cosine(vector, anchor_vectors[role]) if role in anchor_vectors else 0.0
        lexical_boost = 0.08 * sum(bool(re.search(pattern, lower, re.I)) for pattern in ROLE_PATTERNS.get(role, []))
        raw_scores.append(max(-1.0, similarity) + lexical_boost)
    probabilities = _softmax(raw_scores, temperature)
    signature = {role: round(float(value), 6) for role, value in zip(roles, probabilities)}
    dominant = max(signature, key=signature.get) if signature else "other"
    return signature, dominant


def _split_oversized_text(text: str, max_tokens: int) -> list[str]:
    """Split an atomic sentence/table cell so the configured hard limit is real."""
    remaining = text.strip()
    if not remaining or estimate_tokens(remaining) <= max_tokens:
        return [remaining] if remaining else []
    output: list[str] = []
    while estimate_tokens(remaining) > max_tokens:
        protected = protected_scientific_spans(remaining)
        candidates = [
            match.end() for match in re.finditer(r"[\s,;:，；：]+", remaining)
            if match.end() < len(remaining) and not any(a < match.end() < b for a, b in protected)
        ]
        # MinerU tables concatenate rows without whitespace. Row/cell closing
        # tags are safe boundaries; ignoring them made whole large tables atomic.
        row_ends={m.end() for m in re.finditer(r'</tr\s*>',remaining,re.I)}
        cell_ends={m.end() for m in re.finditer(r'</(?:td|th)\s*>',remaining,re.I)}
        candidates=sorted(set(candidates)|{p for p in row_ends|cell_ends if p<len(remaining)})
        best = 0
        preferred = 0
        for position in candidates:
            token_count = estimate_tokens(remaining[:position])
            if token_count > max_tokens:
                break
            best = position
            if token_count >= int(max_tokens * 0.55) and (position in row_ends or remaining[position - 1] in ",;:，；："):
                preferred = position
        split_at = preferred or best
        if split_at <= 0:
            # Never fall back to a character offset.  Cutting within a word,
            # chemical formula, DOI or numerical value silently corrupts the
            # evidence.  Preserve such an unsplittable atomic cell intact; the
            # corpus auditor will flag the exceptional overlong unit for a
            # human decision instead of admitting damaged text to retrieval.
            split_at = candidates[0] if candidates else len(remaining)
        prefix = remaining[:split_at].strip()
        if not prefix:
            split_at = min(len(remaining), max(1, split_at + 1))
            prefix = remaining[:split_at].strip()
        output.append(prefix)
        remaining = remaining[split_at:].strip()
        if not remaining:
            break
    if remaining:
        output.append(remaining)
    return output


def build_sentences(
    document: ParsedDocument, config: WeakGuidedConfig,
) -> tuple[list[ScientificSentence], list[dict], dict[str, str]]:
    anchors, abstract_segments = _abstract_anchors(document)
    anchor_vectors = {role: hashing_embedding(text) for role, text in anchors.items()}
    lexicon = _load_lexicon(config.object_lexicon_path)
    sentences: list[ScientificSentence] = []
    paragraph_index = 0
    for unit in document.units:
        if unit.kind not in {"paragraph", "caption", "table", "formula"} or not unit.clean_text:
            continue
        clean_sentences = split_sentences(unit.clean_text)
        raw_sentences = split_sentences(unit.raw_text)
        sentence_position = 0
        for local_index, clean_text in enumerate(clean_sentences):
            raw_text = raw_sentences[local_index] if local_index < len(raw_sentences) else clean_text
            clean_parts = _split_oversized_text(clean_text, config.chunk_max_tokens)
            raw_parts = _split_oversized_text(raw_text, config.chunk_max_tokens)
            if len(raw_parts) != len(clean_parts):
                raw_parts = list(clean_parts)
            for clean_part, raw_part in zip(clean_parts, raw_parts):
                signature, dominant = _function_signature(
                    clean_part, anchors, anchor_vectors, config.signature_temperature,
                )
                ordinal = len(sentences)
                sentences.append(ScientificSentence(
                    sentence_id="s_" + stable_id(document.document_id, str(ordinal), clean_part),
                    ordinal=ordinal, raw_text=raw_part, clean_text=clean_part,
                    unit_order=unit.order, paragraph_index=paragraph_index,
                    sentence_in_paragraph=sentence_position, page=unit.page,
                    section_path=list(unit.section_path), function_signature=signature,
                    dominant_function=dominant, objects=_extract_objects(clean_part, lexicon),
                ))
                sentence_position += 1
        paragraph_index += 1
    return sentences, abstract_segments, anchors


def score_boundaries(
    sentences: list[ScientificSentence], config: WeakGuidedConfig,
) -> list[BoundaryDecision]:
    decisions: list[BoundaryDecision] = []
    vectors = [hashing_embedding(sentence.clean_text) for sentence in sentences]
    w = config.weights
    for index, (left, right) in enumerate(zip(sentences, sentences[1:])):
        semantic = min(1.0, max(0.0, 1 - cosine(vectors[index], vectors[index + 1])))
        function = _js_divergence(left.function_signature, right.function_signature)
        paragraph = int(left.paragraph_index != right.paragraph_index)
        heading = int(left.section_path != right.section_path)
        object_change = _object_change(left.objects, right.objects, config.object_jaccard_threshold)
        total = (
            w.semantic * semantic + w.function * function + w.paragraph * paragraph
            + w.heading * heading + w.object * object_change
        )
        decisions.append(BoundaryDecision(
            boundary_index=index, left_sentence_id=left.sentence_id, right_sentence_id=right.sentence_id,
            semantic_change=round(semantic, 6), function_change=round(function, 6),
            paragraph_boundary=paragraph, heading_change=heading, object_change=object_change,
            total_score=round(total, 6), threshold=config.threshold,
            candidate=total >= config.threshold,
            left_function=left.dominant_function, right_function=right.dominant_function,
            left_objects=left.objects, right_objects=right.objects,
        ))
    return decisions


def _merge_objects(sentences: list[ScientificSentence]) -> dict[str, list[str]]:
    merged: dict[str, set[str]] = {}
    for sentence in sentences:
        for category, values in sentence.objects.items():
            merged.setdefault(category, set()).update(values)
    return {category: sorted(values) for category, values in merged.items()}


def _sentence_groups(
    sentences: list[ScientificSentence], decisions: list[BoundaryDecision], config: WeakGuidedConfig,
) -> list[tuple[list[ScientificSentence], str, str]]:
    groups: list[tuple[list[ScientificSentence], str, str]] = []
    current: list[ScientificSentence] = []
    start_reason = "document_start"
    for index, sentence in enumerate(sentences):
        proposed_tokens = estimate_tokens(" ".join(item.clean_text for item in current + [sentence]))
        if current and proposed_tokens > config.chunk_max_tokens:
            boundary_before = decisions[index - 1]
            boundary_before.current_block_tokens = estimate_tokens(
                " ".join(item.clean_text for item in current)
            )
            boundary_before.actual_split = True
            boundary_before.split_reason = "forced_max"
            groups.append((current, start_reason, "forced_max"))
            current = []
            start_reason = "forced_max"
        current.append(sentence)
        current_tokens = estimate_tokens(" ".join(item.clean_text for item in current))
        if index >= len(decisions):
            continue
        boundary = decisions[index]
        boundary.current_block_tokens = current_tokens
        formula_split = boundary.candidate and current_tokens >= config.chunk_min_tokens
        forced_max = current_tokens >= config.chunk_max_tokens
        section_boundary = (
            index + 1 < len(sentences)
            and sentence.section_path != sentences[index + 1].section_path
        )
        if section_boundary or formula_split or forced_max:
            reason = "section_boundary" if section_boundary else ("B_i_threshold" if formula_split else "forced_max")
            boundary.actual_split = True
            boundary.split_reason = reason
            groups.append((current, start_reason, reason))
            current = []
            start_reason = reason
        elif boundary.candidate:
            boundary.split_reason = "candidate_below_min"
    if current:
        groups.append((current, start_reason, "document_end"))

    # Merge a very short tail only when it stays in the same section and does not exceed the hard maximum.
    if len(groups) >= 2:
        tail, tail_start, tail_end = groups[-1]
        previous, previous_start, _ = groups[-2]
        combined_tokens = estimate_tokens(" ".join(item.clean_text for item in previous + tail))
        if (
            estimate_tokens(" ".join(item.clean_text for item in tail)) < config.chunk_min_tokens
            and previous[-1].section_path == tail[0].section_path
            and combined_tokens <= config.chunk_max_tokens
        ):
            merged_boundary = decisions[previous[-1].ordinal]
            merged_boundary.actual_split = False
            merged_boundary.split_reason = "merged_short_tail"
            groups[-2] = (previous + tail, previous_start, tail_end)
            groups.pop()
    return groups


def _join_with_spans(group: list[ScientificSentence]) -> tuple[str, str, list[dict]]:
    clean_parts: list[str] = []
    raw_parts: list[str] = []
    spans: list[dict] = []
    clean_cursor = 0
    raw_cursor = 0
    for sentence in group:
        if clean_parts:
            clean_cursor += 1
            raw_cursor += 1
        clean_start = clean_cursor
        raw_start = raw_cursor
        clean_parts.append(sentence.clean_text)
        raw_parts.append(sentence.raw_text)
        clean_cursor += len(sentence.clean_text)
        raw_cursor += len(sentence.raw_text)
        spans.append({
            "sentence_id": sentence.sentence_id,
            "sentence_ordinal": sentence.ordinal,
            "unit_order": sentence.unit_order,
            "page": sentence.page,
            "clean_start": clean_start,
            "clean_end": clean_cursor,
            "raw_start": raw_start,
            "raw_end": raw_cursor,
            "clean_text": sentence.clean_text,
            "raw_text": sentence.raw_text,
        })
    return " ".join(raw_parts), " ".join(clean_parts), spans


def build_guided_chunks(
    document: ParsedDocument,
    sentences: list[ScientificSentence],
    decisions: list[BoundaryDecision],
    config: WeakGuidedConfig,
) -> list[GuidedChunk]:
    sentence_groups = _sentence_groups(sentences, decisions, config)
    chunks: list[GuidedChunk] = []
    for ordinal, (group, start_reason, end_reason) in enumerate(sentence_groups):
        text_raw, text_clean, sentence_spans = _join_with_spans(group)
        pages = [sentence.page for sentence in group if sentence.page is not None]
        functions = [item for item, _ in Counter(sentence.dominant_function for sentence in group).most_common(3)]
        chunks.append(GuidedChunk(
            chunk_id="chunk_" + stable_id(document.document_id, "weak-guided-v2", str(ordinal), text_clean),
            document_id=document.document_id, ordinal=ordinal,
            sentence_start=group[0].ordinal, sentence_end=group[-1].ordinal,
            source_unit_start=min(sentence.unit_order for sentence in group),
            source_unit_end=max(sentence.unit_order for sentence in group),
            text_raw=text_raw, text_clean=text_clean,
            token_count=estimate_tokens(text_clean), char_count=len(text_clean),
            page_start=min(pages) if pages else None, page_end=max(pages) if pages else None,
            section_path=list(group[0].section_path), dominant_functions=functions,
            boundary_objects=_merge_objects(group), start_reason=start_reason, end_reason=end_reason,
            sentence_spans=sentence_spans,
        ))
    for index, chunk in enumerate(chunks):
        chunk.previous_chunk_id = chunks[index - 1].chunk_id if index else None
        chunk.next_chunk_id = chunks[index + 1].chunk_id if index + 1 < len(chunks) else None
    return chunks


def weak_guided_chunk(
    document: ParsedDocument, config: WeakGuidedConfig | None = None,
) -> tuple[list[ScientificSentence], list[BoundaryDecision], list[GuidedChunk], list[dict], dict[str, str]]:
    cfg = config or WeakGuidedConfig()
    cfg.validate()
    sentences, abstract_segments, anchors = build_sentences(document, cfg)
    decisions = score_boundaries(sentences, cfg)
    chunks = build_guided_chunks(document, sentences, decisions, cfg)
    return sentences, decisions, chunks, abstract_segments, anchors
