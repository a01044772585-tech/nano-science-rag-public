from __future__ import annotations

import importlib.util
import json
import math
import re
import statistics
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .models import ParsedDocument, TextUnit
from .text import join_wrapped_lines, normalize_space, stable_id


COMMON_HEADINGS = {
    "abstract", "introduction", "background", "related work", "methods",
    "materials and methods", "experimental", "experimental section",
    "results", "results and discussion", "discussion", "conclusion",
    "conclusions", "supporting information", "acknowledgements",
    "acknowledgments", "author contributions", "references", "bibliography",
}


def _heading_level(text: str, font_size: float, median_font: float, bold: bool) -> int | None:
    clean = re.sub(r"\s+", " ", text).strip()
    lower = re.sub(r"^[\d.\s]+", "", clean).lower().rstrip(":")
    if lower in COMMON_HEADINGS:
        return 1
    number = re.match(r"^(\d+(?:\.\d+)*)[.)]?\s+([A-Za-z][A-Za-z'’-]{2,})", clean)
    root_number = int(number.group(1).split(".")[0]) if number else None
    if number and root_number is not None and 1 <= root_number <= 20 and len(clean) <= 160:
        return min(4, number.group(1).count(".") + 1)
    if len(clean) <= 140 and not clean.endswith((".", ",", ";")):
        if font_size >= max(12.0, median_font * 1.28):
            return 1
        if font_size >= max(10.5, median_font * 1.12):
            return 2
    return None


def _smart_join_words(words: list[dict[str, Any]]) -> str:
    text = ""
    for word in sorted(words, key=lambda item: float(item.get("x0", 0))):
        value = str(word.get("text", "")).strip()
        if not value:
            continue
        if not text:
            text = value
        elif value[0] in ",.;:!?)]}%" or text.endswith(("(", "[", "{", "/")):
            text += value
        elif value in {"−", "-", "+", "/"}:
            text += value
        else:
            text += " " + value
    return normalize_space(text)


def _extract_page_lines(page: Any, page_number: int) -> list[dict[str, Any]]:
    words = page.extract_words(
        x_tolerance=2,
        y_tolerance=3,
        keep_blank_chars=False,
        use_text_flow=False,
        extra_attrs=["fontname", "size", "upright"],
    )
    # Publisher access notices are often printed as 90-degree text down the
    # page edge (notably Wiley).  Mixing those glyphs into the horizontal
    # reading order creates thousands of spaced letters and used to force an
    # otherwise born-digital PDF through slow MinerU vision parsing.  Rotated
    # text is marginal publishing noise for this corpus; diagrams/images are
    # already intentionally excluded from the text-only fast path.
    words = [word for word in words if word.get("upright", True) is not False]
    groups: list[list[dict[str, Any]]] = []
    for word in sorted(words, key=lambda item: (float(item.get("top", 0)), float(item.get("x0", 0)))):
        top = float(word.get("top", 0))
        target = None
        for group in reversed(groups[-8:]):
            mean_top = sum(float(item.get("top", 0)) for item in group) / len(group)
            if abs(mean_top - top) <= 2.8:
                target = group
                break
        if target is None:
            groups.append([word])
        else:
            target.append(word)

    lines: list[dict[str, Any]] = []
    for group in groups:
        ordered_words = sorted(group, key=lambda item: float(item.get("x0", 0)))
        segments: list[list[dict[str, Any]]] = [[]]
        for word in ordered_words:
            if segments[-1]:
                previous_word = segments[-1][-1]
                gap = float(word.get("x0", 0)) - float(previous_word.get("x1", 0))
                crosses_gutter = (
                    float(previous_word.get("x1", 0)) <= float(page.width) * 0.51
                    and float(word.get("x0", 0)) >= float(page.width) * 0.49
                )
                typical_size = float(word.get("size", 0) or 0)
                if crosses_gutter and typical_size <= 12.0 and gap >= 3.5:
                    segments.append([])
            segments[-1].append(word)
        for segment in segments:
            text = _smart_join_words(segment)
            if not text:
                continue
            x0 = min(float(word.get("x0", 0)) for word in segment)
            x1 = max(float(word.get("x1", 0)) for word in segment)
            top = min(float(word.get("top", 0)) for word in segment)
            bottom = max(float(word.get("bottom", top)) for word in segment)
            sizes = [float(word.get("size", 0) or 0) for word in segment]
            fonts = [str(word.get("fontname", "")).lower() for word in segment]
            bold_words = sum("bold" in font or "semibold" in font for font in fonts)
            lines.append({
                "text": text,
                "page": page_number,
                "x0": x0,
                "x1": x1,
                "top": top,
                "bottom": bottom,
                "page_height": float(page.height),
                "font_size": statistics.median(sizes) if sizes else 0.0,
                "bold": bold_words >= max(1, len(fonts) * 0.65),
                "column": "unknown",
            })
    return _reading_order(lines, float(page.width))


def _remove_repeated_marginal_lines(lines: list[dict[str, Any]], page_count: int) -> list[dict[str, Any]]:
    """Remove only clear page numbers and repeated headers/footers."""
    if not lines:
        return []
    marginal: dict[str, set[int]] = {}
    for line in lines:
        near_margin = line["top"] <= 45 or line["bottom"] >= line["page_height"] - 45
        normalized = re.sub(r"\s+", " ", line["text"]).strip().casefold()
        if near_margin and 1 < len(normalized) <= 160:
            marginal.setdefault(normalized, set()).add(int(line["page"]))
    repeated_threshold = max(2, math.ceil(page_count * 0.5))
    repeated = {text for text, pages in marginal.items() if len(pages) >= repeated_threshold}
    output: list[dict[str, Any]] = []
    for line in lines:
        near_margin = line["top"] <= 45 or line["bottom"] >= line["page_height"] - 45
        normalized = re.sub(r"\s+", " ", line["text"]).strip().casefold()
        clear_page_number = near_margin and bool(re.fullmatch(r"(?:page\s*)?\d{1,5}", normalized))
        journal_footer = near_margin and bool(
            re.search(r"\bvol\s+\d+\b", normalized)
            and re.search(r"\b(?:nature|science|cell)\b", normalized)
        )
        running_label = int(line["page"]) > 1 and line["top"] < 80 and normalized in {
            "research letter", "research article", "article", "letter",
        }
        if clear_page_number or journal_footer or running_label or (page_count >= 2 and near_margin and normalized in repeated):
            continue
        output.append(line)
    return output


def _reading_order(lines: list[dict[str, Any]], page_width: float) -> list[dict[str, Any]]:
    if not lines:
        return []
    middle = page_width / 2
    left = [line for line in lines if line["x1"] <= middle + 20]
    right = [line for line in lines if line["x0"] >= middle - 20]
    two_columns = len(left) >= 7 and len(right) >= 7
    if not two_columns:
        for line in lines:
            line["column"] = "single"
        return sorted(lines, key=lambda line: (line["top"], line["x0"]))

    full: list[dict[str, Any]] = []
    column_lines: list[dict[str, Any]] = []
    for line in lines:
        width = line["x1"] - line["x0"]
        crosses_middle = line["x0"] < middle - 25 and line["x1"] > middle + 25
        if width >= page_width * 0.70 or crosses_middle:
            line["column"] = "full"
            full.append(line)
        elif line["x0"] < middle:
            line["column"] = "left"
            column_lines.append(line)
        else:
            line["column"] = "right"
            column_lines.append(line)

    anchors = sorted(full, key=lambda line: line["top"])
    output: list[dict[str, Any]] = []
    previous_bottom = -1.0
    for anchor in anchors + [{"top": float("inf"), "bottom": float("inf"), "column": "end"}]:
        band = [
            line for line in column_lines
            if previous_bottom <= line["top"] < anchor["top"]
        ]
        output.extend(sorted((line for line in band if line["column"] == "left"), key=lambda x: x["top"]))
        output.extend(sorted((line for line in band if line["column"] == "right"), key=lambda x: x["top"]))
        if anchor.get("column") != "end":
            output.append(anchor)
        previous_bottom = anchor["bottom"]
    return output


def _lines_to_units(lines: list[dict[str, Any]]) -> list[TextUnit]:
    sizes = [line["font_size"] for line in lines if line["font_size"] > 0 and len(line["text"]) > 20]
    median_font = statistics.median(sizes) if sizes else 10.0
    units: list[TextUnit] = []
    paragraph_lines: list[dict[str, Any]] = []

    def flush() -> None:
        if not paragraph_lines:
            return
        text = join_wrapped_lines(line["text"] for line in paragraph_lines)
        if text:
            units.append(TextUnit(
                order=len(units),
                kind="paragraph",
                raw_text=text,
                page=paragraph_lines[0]["page"],
                bbox=(
                    min(line["x0"] for line in paragraph_lines),
                    min(line["top"] for line in paragraph_lines),
                    max(line["x1"] for line in paragraph_lines),
                    max(line["bottom"] for line in paragraph_lines),
                ),
                font_size=statistics.median(line["font_size"] for line in paragraph_lines),
                font_bold=sum(bool(line["bold"]) for line in paragraph_lines) >= len(paragraph_lines) * 0.65,
            ))
        paragraph_lines.clear()

    previous: dict[str, Any] | None = None
    for line in lines:
        caption = bool(re.match(
            r"^(?:(?:Extended\s+Data\s+)?Fig(?:ure)?|(?:Extended\s+Data\s+)?Table|Scheme)\s*\.?\s*[A-Z]?\d+",
            line["text"], re.I,
        ))
        level = None if caption else _heading_level(line["text"], line["font_size"], median_font, line["bold"])
        if level is not None:
            flush()
            units.append(TextUnit(
                order=len(units), kind="heading", raw_text=line["text"], page=line["page"],
                bbox=(line["x0"], line["top"], line["x1"], line["bottom"]),
                font_size=line["font_size"], heading_level=level,
                font_bold=line["bold"],
            ))
            previous = line
            continue
        if caption:
            flush()
            units.append(TextUnit(
                order=len(units), kind="caption", raw_text=line["text"], page=line["page"],
                bbox=(line["x0"], line["top"], line["x1"], line["bottom"]),
                font_size=line["font_size"],
                font_bold=line["bold"],
            ))
            previous = line
            continue
        should_break = False
        if paragraph_lines and previous is not None:
            gap = line["top"] - previous["bottom"]
            different_page = line["page"] != previous["page"]
            different_column = line["column"] != previous["column"]
            different_emphasis = bool(line["bold"]) != bool(previous["bold"])
            indentation = abs(line["x0"] - previous["x0"])
            should_break = different_page or different_column or different_emphasis or gap > max(5.5, median_font * 0.85)
            if indentation > 14 and paragraph_lines[-1]["text"].endswith((".", ";", ":")):
                should_break = True
        if should_break:
            flush()
        paragraph_lines.append(line)
        previous = line
    flush()
    for index, unit in enumerate(units):
        unit.order = index
    return units


def _assign_section_paths(units: list[TextUnit]) -> None:
    stack: list[str] = []
    for unit in units:
        if unit.kind == "heading":
            level = max(1, unit.heading_level or 1)
            stack = stack[: level - 1]
            stack.append(unit.raw_text)
            unit.section_path = list(stack)
        else:
            unit.section_path = list(stack)


def _guess_title(units: list[TextUnit], fallback: str) -> str:
    first_page = [unit for unit in units if unit.page in (None, 1) and len(unit.raw_text) >= 8]
    if not first_page:
        return fallback
    candidates = [unit for unit in first_page[:18] if unit.kind == "heading"] or first_page[:8]
    best = max(candidates, key=lambda unit: (unit.font_size or 0, len(unit.raw_text)))
    title_units = [
        unit for unit in first_page
        if unit.kind == "heading"
        and abs(unit.order - best.order) <= 2
        and (unit.font_size or 0) >= (best.font_size or 0) * 0.9
    ]
    return normalize_space(" ".join(unit.raw_text for unit in title_units))[:500] or fallback


def _extract_abstract(units: list[TextUnit]) -> str:
    collecting = False
    parts: list[str] = []
    for unit in units:
        label = re.sub(r"^[\d.\s]+", "", unit.raw_text).strip().lower().rstrip(":")
        if unit.kind == "heading" and label == "abstract":
            collecting = True
            continue
        if collecting and unit.kind == "heading":
            break
        if collecting and unit.kind in {"paragraph", "caption"}:
            parts.append(unit.raw_text)
    explicit = normalize_space(" ".join(parts))
    if explicit:
        return explicit

    # Many publisher Markdown exports (notably ACS) put `ABSTRACT:` at the
    # start of a normal paragraph instead of creating an Abstract heading.
    # Collect that paragraph and wrapped continuation paragraphs until
    # Keywords or the first real section heading.
    inline_parts: list[str] = []
    collecting_inline = False
    for unit in units:
        value = normalize_space(unit.raw_text)
        inline_match = re.match(r"^abstract\s*[:.\-—]\s*(.+)$", value, re.I)
        if inline_match:
            collecting_inline = True
            inline_parts.append(inline_match.group(1))
            continue
        if not collecting_inline:
            continue
        if unit.kind == "heading" or re.match(r"^(?:key\s*words?|keywords?|关键词)\s*[:：]", value, re.I):
            break
        if unit.kind in {"paragraph", "caption"}:
            inline_parts.append(value)
        if len(inline_parts) >= 4:
            break
    inline = normalize_space(" ".join(inline_parts))
    if inline:
        return inline
    lead_candidates = [
        unit.raw_text for unit in units
        if unit.page == 1 and unit.kind == "paragraph" and unit.font_bold and len(unit.raw_text) >= 180
    ]
    return normalize_space(" ".join(lead_candidates[:2]))


def parse_pdf_pdfplumber(path: Path) -> ParsedDocument:
    import pdfplumber

    lines: list[dict[str, Any]] = []
    with pdfplumber.open(path) as pdf:
        for page_number, page in enumerate(pdf.pages, start=1):
            lines.extend(_extract_page_lines(page, page_number))
        metadata = dict(pdf.metadata or {})
        metadata["page_count"] = len(pdf.pages)
    lines = _remove_repeated_marginal_lines(lines, int(metadata["page_count"]))
    units = _lines_to_units(lines)
    _assign_section_paths(units)
    title = _guess_title(units, path.stem)
    abstract = _extract_abstract(units)
    return ParsedDocument(
        document_id=stable_id(str(path.resolve()), title),
        source_path=str(path.resolve()),
        parser_backend="pdfplumber-layout-v1",
        title=title,
        abstract=abstract,
        units=units,
        metadata=metadata,
    )


def parse_markdown(path: Path, text: str | None = None, backend: str = "markdown-v1") -> ParsedDocument:
    content = text if text is not None else path.read_text(encoding="utf-8")
    # A display equation is one atomic paragraph even with blank lines inside.
    # Its delimiters must never become standalone chunks.
    content = re.sub(r'(?<!\\)\$\$[\s\S]*?(?<!\\)\$\$', lambda m: re.sub(r'\s+',' ',m.group()), content)
    units: list[TextUnit] = []
    buffer: list[str] = []
    current_page: int | None = None
    buffer_page: int | None = None

    def strip_inline_markdown(value: str) -> str:
        from .text import protected_scientific_spans
        protected=[]
        for a,b in reversed(protected_scientific_spans(value)):
            token=f'ZXQSCIENTIFIC{len(protected)}QXZ'
            protected.append((token,value[a:b]))
            value=value[:a]+token+value[b:]
        value = re.sub(r"!\[([^]]*)\]\([^)]*\)", r"\1", value)
        value = re.sub(r"\[([^]]+)\]\([^)]*\)", r"\1", value)
        value = re.sub(r"(?<!\\)(?:\*\*|__)(.+?)(?:\*\*|__)", r"\1", value)
        value = re.sub(r"(?<!\\)(?:\*|_)(.+?)(?:\*|_)", r"\1", value)
        for token,original in protected:value=value.replace(token,original)
        return normalize_space(value)

    def flush() -> None:
        nonlocal buffer_page
        if buffer:
            raw_value = normalize_space(" ".join(buffer))
            value = strip_inline_markdown(raw_value)
            if value:
                bold = bool(re.fullmatch(r"\s*(?:\*\*|__)[\s\S]+(?:\*\*|__)\s*", raw_value))
                units.append(TextUnit(
                    order=len(units), kind="paragraph", raw_text=value,
                    page=buffer_page, font_bold=bold,
                ))
            buffer.clear()
            buffer_page = None

    for raw_line in content.splitlines():
        line = raw_line.strip()
        page_match = re.fullmatch(r"<!--\s*page\s*:\s*(\d+)\s*-->", line, re.I)
        if page_match:
            flush()
            current_page = int(page_match.group(1))
            continue
        match = re.match(r"^(#{1,6})\s+(.+)$", line)
        if match:
            flush()
            units.append(TextUnit(
                order=len(units), kind="heading", raw_text=strip_inline_markdown(match.group(2).strip()),
                heading_level=len(match.group(1)), page=current_page,
            ))
        elif (
            len(line) <= 180
            and re.fullmatch(
                r"(?:(?:Supplementary|Supporting)\s+"
                r"(?:Notes?|Methods?|Experimental(?:\s+Section)?|Results?|References?)"
                r"|(?:Supplementary\s+)?Note\.?\s*[A-Z]?\d+)"
                r"(?:\s*[:\-\u2013\u2014]\s*[^.!?]+)?",
                line,
                re.I,
            )
        ):
            # SI publishers frequently render semantic section labels and
            # table/figure titles as bold paragraphs rather than Markdown
            # headings.  Promote them so chunks do not merge unrelated SI
            # notes, tables, captions, and experimental procedures.
            flush()
            units.append(TextUnit(
                order=len(units), kind="heading", raw_text=strip_inline_markdown(line),
                heading_level=2, page=current_page,
            ))
        elif re.match(
            r"^(?:(?:Supplementary|Supporting)\s+)?"
            r"(?:Table|Fig(?:ure)?|Scheme)\.?\s*[A-Z]?\d+\b",
            line,
            re.I,
        ):
            # Figure/table labels can be long, sentence-like captions.  A
            # declarative statement after the label is scientific prose, not a
            # structural heading; keeping it as a paragraph prevents the SI
            # visual-noise policy from dropping an explicit result statement.
            flush()
            units.append(TextUnit(
                order=len(units),
                kind=(
                    "paragraph" if re.search(
                        r"\b(?:shows?|showed|indicates?|demonstrates?|reveals?|confirms?)\s+(?:that\s+)?",
                        line,
                        re.I,
                    ) else "caption"
                ),
                raw_text=strip_inline_markdown(line),
                page=current_page,
            ))
        elif re.match(r"^>\s*(?:\*\*)?(?:Caption|Fig(?:ure)?|Table|Scheme)\b", line, re.I):
            flush()
            units.append(TextUnit(
                order=len(units), kind="caption",
                raw_text=strip_inline_markdown(re.sub(r"^>\s*", "", line)), page=current_page,
            ))
        elif re.match(r"^\|.*\|$", line):
            flush()
            if not re.fullmatch(r"\|?[\s:|-]+\|?", line):
                units.append(TextUnit(
                    order=len(units), kind="table", raw_text=line, page=current_page,
                ))
        elif re.match(r"^\$\$|^\\\[", line):
            flush()
            units.append(TextUnit(
                order=len(units), kind="formula", raw_text=line, page=current_page,
            ))
        elif not line:
            flush()
        elif re.match(r"^!\[[^]]*\]\([^)]*\)$", line):
            flush()
        else:
            if not buffer:
                buffer_page = current_page
            buffer.append(line)
    flush()
    _assign_section_paths(units)
    early_headings = [
        unit for unit in units[:15]
        if unit.kind == "heading" and unit.heading_level == 1
        and unit.raw_text.casefold() not in {"letter", "article", "research", "research letter"}
        and not re.search(r"doi\.org|www\.|https?://", unit.raw_text, re.I)
    ]
    # Accepted-article PDFs frequently put the real title in a metadata line
    # (`Title: ...`) while the first H1 is only the publisher masthead
    # ("Angewandte ..."). Prefer the explicit title field when present so
    # DOI context pairing and retrieval labels use the scientific article
    # title, not the journal name.
    explicit_title = ""
    for unit in units[:30]:
        match = re.match(r"^title\s*:\s*(.+)$", unit.raw_text.strip(), re.I)
        if match and len(match.group(1).strip()) >= 20:
            explicit_title = normalize_space(match.group(1))[:500]
            break
    if explicit_title:
        title = explicit_title
    else:
        title_parts: list[str] = []
        if early_headings:
            first = early_headings[0]
            title_parts.append(first.raw_text)
            for candidate in early_headings[1:]:
                if candidate.order == first.order + len(title_parts) and len(" ".join(title_parts)) < 220:
                    title_parts.append(candidate.raw_text)
                else:
                    break
        title = normalize_space(" ".join(title_parts)) if title_parts else path.stem
    abstract = _extract_abstract(units)
    if not abstract:
        bold_candidates = [
            unit.raw_text for unit in units[:30]
            if unit.kind == "paragraph" and unit.font_bold and len(unit.raw_text) >= 150
        ]
        abstract = normalize_space(" ".join(bold_candidates[:1]))
    if not abstract:
        lead_patterns = re.compile(
            r"\b(?:here\s+we|this\s+(?:study|work)|we\s+(?:develop|report|investigate|show|demonstrate|observe)|"
            r"results?|method|synthesi[sz]|measur|characteri[sz]|nanoparticle|material)\b",
            re.I,
        )
        lead_candidates = [
            unit.raw_text for unit in units[:30]
            if unit.kind == "paragraph" and 160 <= len(unit.raw_text) <= 5000
            and lead_patterns.search(unit.raw_text)
        ]
        abstract = normalize_space(lead_candidates[0]) if lead_candidates else ""
    return ParsedDocument(
        document_id=stable_id(str(path.resolve()), title), source_path=str(path.resolve()),
        parser_backend=backend, title=title, abstract=abstract, units=units,
        metadata={},
    )


def parse_pdf_docling(path: Path) -> ParsedDocument:
    from docling.document_converter import DocumentConverter

    result = DocumentConverter().convert(path)
    markdown = result.document.export_to_markdown()
    parsed = parse_markdown(path, markdown, backend="docling-markdown-v1")
    parsed.metadata["docling_json_available"] = True
    return parsed


def parse_document(path: str | Path, backend: str = "auto") -> ParsedDocument:
    source = Path(path)
    if not source.exists():
        raise FileNotFoundError(source)
    suffix = source.suffix.lower()
    if suffix in {".md", ".markdown", ".txt"}:
        return parse_markdown(source)
    if suffix != ".pdf":
        raise ValueError(f"Unsupported file type: {source.suffix}")
    if backend == "docling":
        if importlib.util.find_spec("docling") is None:
            raise RuntimeError("Docling is not installed. Use --parser pdfplumber or install requirements-full.txt")
        return parse_pdf_docling(source)
    if backend not in {"auto", "pdfplumber"}:
        raise ValueError(f"Unknown parser backend: {backend}")
    return parse_pdf_pdfplumber(source)


def save_parsed(document: ParsedDocument, output_path: str | Path) -> None:
    destination = Path(output_path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(json.dumps(document.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
