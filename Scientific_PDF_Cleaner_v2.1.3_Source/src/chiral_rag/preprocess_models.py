from __future__ import annotations

from dataclasses import asdict, dataclass, field


@dataclass
class ScientificSentence:
    sentence_id: str
    ordinal: int
    raw_text: str
    clean_text: str
    unit_order: int
    paragraph_index: int
    sentence_in_paragraph: int
    page: int | None
    section_path: list[str]
    function_signature: dict[str, float] = field(default_factory=dict)
    dominant_function: str = "other"
    objects: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class BoundaryDecision:
    boundary_index: int
    left_sentence_id: str
    right_sentence_id: str
    semantic_change: float
    function_change: float
    paragraph_boundary: int
    heading_change: int
    object_change: int
    total_score: float
    threshold: float
    candidate: bool
    current_block_tokens: int = 0
    actual_split: bool = False
    split_reason: str = ""
    left_function: str = "other"
    right_function: str = "other"
    left_objects: dict[str, list[str]] = field(default_factory=dict)
    right_objects: dict[str, list[str]] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class GuidedChunk:
    chunk_id: str
    document_id: str
    ordinal: int
    sentence_start: int
    sentence_end: int
    source_unit_start: int
    source_unit_end: int
    text_raw: str
    text_clean: str
    token_count: int
    char_count: int
    page_start: int | None
    page_end: int | None
    section_path: list[str]
    dominant_functions: list[str]
    boundary_objects: dict[str, list[str]]
    start_reason: str
    end_reason: str
    previous_chunk_id: str | None = None
    next_chunk_id: str | None = None
    sentence_spans: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)
