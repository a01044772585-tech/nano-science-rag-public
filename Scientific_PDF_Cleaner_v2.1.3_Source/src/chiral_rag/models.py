from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class TextUnit:
    order: int
    kind: str
    raw_text: str
    clean_text: str = ""
    page: int | None = None
    bbox: tuple[float, float, float, float] | None = None
    font_size: float | None = None
    font_bold: bool = False
    heading_level: int | None = None
    section_path: list[str] = field(default_factory=list)


@dataclass
class ParsedDocument:
    document_id: str
    source_path: str
    parser_backend: str
    title: str
    abstract: str
    units: list[TextUnit]
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        data["source_path"] = str(Path(self.source_path))
        return data


@dataclass
class AbstractSegment:
    role: str
    text: str
    sentence_index: int


@dataclass
class ParentChunk:
    parent_id: str
    document_id: str
    version: str
    section_path: list[str]
    text_raw: str
    text_clean: str
    token_count: int
    page_start: int | None
    page_end: int | None
    source_unit_start: int
    source_unit_end: int


@dataclass
class ChildChunk:
    child_id: str
    parent_id: str
    document_id: str
    version: str
    ordinal: int
    section_path: list[str]
    text_raw: str
    text_clean: str
    text_for_embedding: str
    token_count: int
    page_start: int | None
    page_end: int | None
    previous_child_id: str | None = None
    next_child_id: str | None = None
    abstract_role: str = "other"
    role_scores: dict[str, float] = field(default_factory=dict)
    has_anaphora: bool = False
    figure_refs: list[str] = field(default_factory=list)
    numbers: list[dict[str, str]] = field(default_factory=list)


@dataclass
class CleaningReport:
    source_units: int = 0
    kept_units: int = 0
    removed_front_matter: int = 0
    removed_author_lines: int = 0
    removed_back_sections: int = 0
    removed_reference_units: int = 0
    removed_inline_citations: int = 0
    removed_visual_units: int = 0
    removed_samples: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
