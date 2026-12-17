from __future__ import annotations

import copy
import re
import unicodedata

from .models import CleaningReport, ParsedDocument, TextUnit
from .text import normalize_space


REFERENCE_HEADINGS = {
    "references", "reference", "references and notes", "cited references",
    "bibliography", "literature", "literature cited", "works cited",
    "参考文献", "参考资料", "引用文献", "文献",
}
ONLINE_HEADINGS = {"online content", "online-only content", "在线内容"}
BACK_SECTIONS = {
    "acknowledgement", "acknowledgements", "acknowledgment", "acknowledgments",
    "author contributions", "author contribution", "author information",
    "corresponding author", "reviewer information", "funding", "funding information",
    "conflict of interest", "conflicts of interest", "competing interests",
    "data availability", "data availability statement", "code availability",
    "additional information", "associated content", "supporting information",
    "supplementary information", "ethics statement", "reporting summary",
    "authors", "author", "corresponding authors", "corresponding author",
    "notes", "biography", "biographies", "about the authors",
    "declaration of competing interest", "credit authorship contribution statement",
    "institutional review board statement", "informed consent statement",
    "consent for publication", "copyright information",
    "作者信息", "作者简介", "作者贡献", "通讯作者", "作者单位",
    "致谢", "鸣谢", "基金项目", "基金资助", "利益冲突", "竞争性利益",
    "数据可用性", "代码可用性", "补充材料", "附加信息",
}
BODY_START = {
    "abstract", "introduction", "background", "results", "results and discussion",
    "findings", "discussion", "conclusion", "conclusions",
}
BODY_RESUME_HEADINGS = {
    "methods", "materials and methods", "experimental", "experimental section",
    "supplementary methods", "supplemental methods", "extended data",
}

PUBLISHER_NOISE = {
    "access", "open access", "article recommendations", "article recommendation",
    "recommended articles", "read online", "view article online", "cite this",
    "download pdf", "share", "metrics & more", "advertisement", "contents",
    "table of contents", "graphical abstract", "highlights",
    "mini-review", "minireview", "review article", "research article",
    "开放获取", "在线阅读", "推荐文章", "目录",
}

PUBLISHER_NAVIGATION_LINE = re.compile(
    r"^(?:"
    r"pubs\.acs\.org(?:/\S+)?(?:\s+article)?|"
    r"(?:access\s+)?metrics\s*&\s*more(?:\s+article\s+recommendations?)?(?:\s+supporting\s+information)?|"
    r"article\s+recommendations?(?:\s+supporting\s+information)?|"
    r"cite\s+this\s*:\s*.+?(?:read\s+online)?|"
    r"read\s+online|"
    r"in\s+the\s+format\s+provided\s+by\s+the\s+authors\s+and\s+unedited|"
    r"acs\s+publications|"
    r"article|"
    r"(?:the\s+)?journal\s+of\s+.+(?:american\s+chemical\s+society)?|"
    r"©\s*\d{4}.+|"
    r"https?://doi\.org/\S+\s+.+\b(?:19|20)\d{2}\b.+"
    r")\s*$",
    re.I,
)

PLAIN_BACK_PREFIXES: tuple[tuple[str, str], ...] = (
    ("acknowledgement", "acknowledgements"),
    ("acknowledgment", "acknowledgements"),
    ("author contribution", "author_contributions"),
    ("reviewer information", "reviewer_information"),
    ("competing interest", "competing_interests"),
    ("conflict of interest", "conflict_of_interest"),
    ("funding information", "funding"),
    ("data availability", "data_availability"),
    ("code availability", "code_availability"),
    ("additional information", "additional_information"),
    ("supplementary information", "supplementary_information"),
    ("supporting information", "supporting_information"),
    ("reprints and permissions", "reprints_and_permissions"),
    ("correspondence and requests", "correspondence"),
    ("publisher's note", "publisher_note"),
    ("publisher’s note", "publisher_note"),
    ("received:", "publication_dates"),
    ("received ", "publication_dates"),
    ("published online", "publication_dates"),
    ("作者贡献", "author_contributions"),
    ("致谢", "acknowledgements"),
    ("鸣谢", "acknowledgements"),
    ("基金项目", "funding"),
    ("基金资助", "funding"),
    ("利益冲突", "conflict_of_interest"),
    ("数据可用性", "data_availability"),
    ("补充材料", "supplementary_information"),
)

NUMERIC_CITATION = re.compile(
    r"\[\s*\d{1,3}[a-z]?(?:\s*(?:,|;|[-\u2012-\u2015])\s*\d{1,3}[a-z]?)*\s*\]",
    re.I,
)
HTML_NUMERIC_CITATION = re.compile(
    r"<sup>\s*\[?\s*\d{1,3}[a-z]?(?:\s*(?:,|;|[-\u2012-\u2015\u2212])\s*"
    r"\d{1,3}[a-z]?)*\s*\]?\s*</sup>",
    re.I,
)
MARKDOWN_FOOTNOTE_CITATION = re.compile(r"\[\^(?:\d+|[A-Za-z][\w-]*)\]")
AUTHOR_YEAR_CITATION = re.compile(
    r"\((?:[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+(?:\s+et\s+al\.)?"
    r"(?:\s*(?:,|and|&)\s*)?)+,?\s*(?:19|20)\d{2}[a-z]?"
    r"(?:\s*;\s*(?:[A-Z][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+(?:\s+et\s+al\.)?"
    r"(?:\s*(?:,|and|&)\s*)?)+,?\s*(?:19|20)\d{2}[a-z]?)*\)",
)
LATEX_MULTI_NUMERIC_SUPERSCRIPT = re.compile(
    r"\^\s*\{\s*(?:\d\s*){1,3}(?:\s*(?:,|;|[-\u2012-\u2015])\s*(?:\d\s*){1,3})+\s*\}"
)
LATEX_BRACKET_CITATION = re.compile(
    r"\^\s*\{\s*\[\s*(?:\d\s*){1,4}(?:\s*(?:,|;|[-\u2012-\u2015])\s*(?:\d\s*){1,4})*\s*\]\s*\}",
    re.I,
)
TRAILING_BARE_CITATION = re.compile(
    r"([.!?])\s+\d{1,3}[a-z]?(?:\s*(?:,|;|[-\u2012-\u2015\u2212])\s*\d{1,3}[a-z]?)*\s*$",
    re.I,
)
REFERENCE_ENTRY = re.compile(
    r"^\s*(?:"
    r"[\[【〔［]\s*(?P<bracket>\d{1,4})\s*[\]】〕］]|"
    r"\(\s*(?P<paren>\d{1,4})\s*\)|"
    r"(?P<plain>\d{1,4})\s*[.)、．]"
    r")\s*",
    re.I,
)
REFERENCE_YEAR = re.compile(r"\b(?:19|20)\d{2}[a-z]?\b", re.I)
EXTENDED_DATA_START = re.compile(
    r"^\s*extended\s+data\s+(?:fig(?:ure)?|table)\.?\s*\d+\b", re.I,
)

SI_VISUAL_HEADING = re.compile(
    r"^\s*(?:(?:supplementary|supporting|extended\s+data)\s+)?"
    r"(?:fig(?:ure)?|scheme|chart|graph|image|photo(?:graph)?)\.?\s*"
    r"(?:s|ed)?\d+[a-z]?(?:\s*[-:–—.]|\s*$)",
    re.I,
)
SI_VISUAL_REFERENCE = re.compile(
    r"(?<![A-Za-z])(?:supplementary\s+|supporting\s+|extended\s+data\s+)?"
    r"(?:fig(?:ure)?|scheme|chart|graph|image|photo(?:graph)?)\.?\s*"
    r"(?:s|ed)?\d+[a-z]?(?:\s*(?:[,;]|and|&|[-–—])\s*"
    r"(?:s|ed)?\d+[a-z]?)*",
    re.I,
)
SI_PURE_VISUAL_REFERENCE = re.compile(
    r"^\s*(?:(?:see|refer\s+to|shown\s+in|as\s+shown\s+in)\s+)?"
    r"(?:the\s+)?(?:above|below)?\s*"
    r"(?:fig(?:ure)?|scheme|chart|graph|image|photo(?:graph)?)\b",
    re.I,
)


def _strip_si_visual_references(text: str) -> str:
    """Remove figure identifiers without deleting the scientific sentence."""
    value = re.sub(r"!\[[^]]*\]\([^)]*\)", "", text)
    value = re.sub(
        r"\(\s*(?:see\s+|shown\s+in\s+|as\s+shown\s+in\s+)?"
        + SI_VISUAL_REFERENCE.pattern
        + r"\s*\)",
        "",
        value,
        flags=re.I,
    )
    value = SI_VISUAL_REFERENCE.sub("", value)
    value = re.sub(r"\s+([,.;:])", r"\1", value)
    value = re.sub(r"\(\s*\)|\[\s*\]", "", value)
    return normalize_space(value)


def _is_si_visual_noise(unit: TextUnit, normalized: str) -> bool:
    if unit.kind in {"image", "chart", "caption"}:
        return True
    visual_heading = SI_VISUAL_HEADING.match(normalized)
    if visual_heading:
        tail = normalized[visual_heading.end():].lstrip()
        if not re.match(
            r"(?:shows?|showed|indicates?|demonstrates?|reveals?|confirms?)\s+(?:that\s+)?",
            tail,
            re.I,
        ):
            return True
    if _looks_like_caption_continuation(normalized):
        return True
    stripped = _strip_si_visual_references(normalized)
    return bool(SI_PURE_VISUAL_REFERENCE.match(normalized) and len(stripped) < 25)


def _heading_key(text: str) -> str:
    # Publisher exports commonly prefix back-matter headings with decorative
    # glyphs (for example ACS uses "■ REFERENCES").  Treat those glyphs as
    # layout, not as part of the semantic heading.
    value = unicodedata.normalize("NFKC", text)
    value = re.sub(
        r"^[\s\d.:;,_\-\u2012-\u2015#*\u2022\u2023\u25aa-\u25cf\u25a0\u25c6\u25b6\u25b8]+",
        "",
        text,
    ).strip().lower().rstrip(":")
    return re.sub(r"\s+", " ", value)


def _looks_like_author_metadata(text: str) -> bool:
    lower = text.lower()
    if "@" in text or "orcid" in lower or "correspondence" in lower:
        return True
    if re.search(r"\b(department|university|institute|laboratory|college|academy)\b", lower):
        return True
    if re.search(r"\bhttps?://|www\.", lower):
        return True
    if re.match(r"^\s*[†‡§¶#]+", text):
        return True
    if re.match(r"^\s*\d+[a-z]?\s+(?:department|school|college|institute|laboratory)\b", lower):
        return True
    if (
        len(re.findall(r"<sup>\s*\d", text, re.I)) >= 2
        and text.count(",") >= 2
        and re.search(r"\b[A-Z][A-Za-z'’\-]+\s+[A-Z][A-Za-z'’\-]+", text)
    ):
        return True
    return False


def _looks_like_author_list(text: str) -> bool:
    """Conservative front-page author-list detector; never used in body text."""
    value = normalize_space(text).replace("*", "")
    if len(value) > 300 or value.count(",") < 2:
        return False
    if re.search(r"\b(?:mM|μM|nm|mg|mL|synthesis|result|method|solution|particle)s?\b", value, re.I):
        return False
    names = re.findall(r"\b[A-Z][A-Za-z'’\-]+(?:-[A-Z][A-Za-z'’\-]+)?\s+[A-Z][A-Za-z'’\-]+\b", value)
    return len(names) >= 3


def _looks_like_caption_continuation(text: str) -> bool:
    panel_markers = re.findall(r"(?:^|[.;]\s+)[a-h],\s", text, re.I)
    scientific_caption_terms = re.search(
        r"\b(?:Fig(?:ure)?|Table|SEM|TEM|spectrum|spectra|image|wavelength|"
        r"scale\s+bar|polarization)\b",
        text,
        re.I,
    )
    return len(panel_markers) >= 2 and bool(scientific_caption_terms)


def _looks_like_reference_entry(text: str) -> bool:
    match = REFERENCE_ENTRY.match(unicodedata.normalize("NFKC", text))
    if not match:
        return False
    tail = text[match.end():].strip()
    if len(tail) < 12:
        return False
    year_signal = bool(REFERENCE_YEAR.search(tail))
    latin_author_signal = re.search(
        r"(?:\bet\s+al\.?|\s&\s|"
        r"^[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+,\s*[A-Z]|"
        r"^[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+(?:\s+[A-Z][.]?){1,4}[,;])",
        tail,
        re.I,
    )
    chinese_author_signal = re.search(
        r"^[\u4e00-\u9fff·]{2,8}(?:\s*[，,、;；]\s*[\u4e00-\u9fff·]{2,8})+|"
        r"^[\u4e00-\u9fff·]{2,8}\s*等[.，,]",
        tail,
    )
    publication_signal = re.search(
        r"(?:\bdoi\s*:|https?://|\[[JMCNDRP]\]|"
        r"\b(?:vol(?:ume)?|no\.?|pp?\.?|journal|proceedings|press|publisher|"
        r"nature|science|advanced|angew(?:andte)?|chem(?:istry)?|nano|materials?)\b|"
        r"\b\d+\s*\(\s*\d+\s*\)\s*[,.:]|\b\d+\s*[,;:]\s*\d+\s*[-–−]\s*\d+\b|"
        r"期刊|学报|出版社|会议|硕士学位论文|博士学位论文)",
        tail,
        re.I,
    )
    author_signal = bool(latin_author_signal or chinese_author_signal)
    # A numbered scientific list may also contain a year.  Requiring an
    # author plus year/publication evidence keeps experimental steps while
    # removing complete bibliography entries in English or Chinese styles.
    return bool(
        (author_signal and year_signal)
        or (year_signal and publication_signal)
        or (author_signal and publication_signal)
    )


def _reference_number(text: str) -> int | None:
    match = REFERENCE_ENTRY.match(unicodedata.normalize("NFKC", text))
    if not match:
        return None
    value = match.group("bracket") or match.group("paren") or match.group("plain")
    return int(value) if value else None


def _inferred_reference_starts(units: list[TextUnit]) -> set[int]:
    """Find bibliography runs even when MinerU misses the References heading."""
    starts: set[int] = set()
    flags = [_looks_like_reference_entry(normalize_space(unit.raw_text)) for unit in units]
    numbers = [_reference_number(normalize_space(unit.raw_text)) for unit in units]
    for index in range(len(units) - 1):
        if not (flags[index] and flags[index + 1]):
            continue
        left, right = numbers[index], numbers[index + 1]
        sequential = left is not None and right is not None and right in {left, left + 1}
        late_document = index >= max(3, int(len(units) * 0.45))
        if sequential or late_document:
            starts.add(units[index].order)
    return starts


def _looks_like_author_biography(text: str) -> bool:
    value = normalize_space(text)
    lower = value.lower()
    if len(value) > 1800:
        return False
    latin_start = re.match(
        r"^[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+(?:\s+[A-ZÀ-ÖØ-Þ][A-Za-zÀ-ÖØ-öø-ÿ'’\-]+){1,5}\s+"
        r"(?:is|was|has been|has an?|received|obtained|earned|joined|serves|graduated)\b",
        value,
    )
    chinese_start = re.match(r"^[\u4e00-\u9fff·]{2,8}(?:，|,)?(?:现任|曾任|获得|毕业于|就职于)", value)
    cues = re.findall(
        r"\b(?:professor|ph\.?d\.?|doctoral|postdoctoral|degree|university|"
        r"research interests?|research group|joined the|received (?:his|her)|graduated)\b",
        lower,
    )
    chinese_cues = re.findall(r"(?:教授|博士|学位|大学|研究方向|研究兴趣|课题组|博士后)", value)
    return bool((latin_start or chinese_start) and len(cues) + len(chinese_cues) >= 2)


def _looks_like_biography_continuation(text: str) -> bool:
    value = normalize_space(text)
    return bool(
        len(value) <= 1000
        and re.search(
            r"\b(?:his|her|their) (?:main )?research|research (?:interest|focus|group)|"
            r"recently,? (?:his|her|their) research|(?:研究方向|研究兴趣|课题组)",
            value,
            re.I,
        )
    )


def _plain_back_reason(text: str) -> str | None:
    lower = _heading_key(normalize_space(text))
    for prefix, reason in PLAIN_BACK_PREFIXES:
        if lower.startswith(prefix):
            return reason
    return None


def _is_crystallographic_direction(match: re.Match[str]) -> bool:
    content = re.sub(r"\s+", "", match.group(0)[1:-1])
    if not re.fullmatch(r"\d{3}", content):
        return False
    before = match.string[max(0, match.start() - 70):match.start()].lower()
    after = match.string[match.end():match.end() + 70].lower()
    cues = (
        "along", "view", "direction", "axis", "zone axis", "oriented", "orientation",
        "crystal", "facet", "plane", "projection",
    )
    return any(cue in before[-45:] or cue in after[:45] for cue in cues)


def _remove_inline_citations(text: str) -> tuple[str, int]:
    count = 0

    def remove_numeric(match: re.Match[str]) -> str:
        nonlocal count
        if _is_crystallographic_direction(match):
            return match.group(0)
        count += 1
        return ""

    def remove(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return ""

    def remove_latex_if_citation(match: re.Match[str]) -> str:
        nonlocal count
        context = match.string[max(0, match.start() - 120):match.start()].lower()
        cues = re.search(
            r"\b(?:report(?:ed)?|previous(?:ly)?|stud(?:y|ies)|literature|according|"
            r"reference|method|shown|outlined|fig(?:ure)?)\b",
            context,
        )
        if not cues:
            return match.group(0)
        count += 1
        return ""

    cleaned = NUMERIC_CITATION.sub(remove_numeric, text)
    cleaned = AUTHOR_YEAR_CITATION.sub(remove, cleaned)
    cleaned = HTML_NUMERIC_CITATION.sub(remove, cleaned)
    cleaned = MARKDOWN_FOOTNOTE_CITATION.sub(remove, cleaned)
    cleaned = LATEX_BRACKET_CITATION.sub(remove, cleaned)
    cleaned = LATEX_MULTI_NUMERIC_SUPERSCRIPT.sub(remove_latex_if_citation, cleaned)
    # MinerU occasionally loses superscript markup for the last citation in a
    # paragraph, leaving e.g. "... biomolecules. 15".  Requiring preceding
    # sentence punctuation and paragraph end protects measurements such as
    # 600 nm, n=15, years, and crystallographic directions.
    def remove_trailing_bare(match: re.Match[str]) -> str:
        nonlocal count
        count += 1
        return match.group(1)

    cleaned = TRAILING_BARE_CITATION.sub(remove_trailing_bare, cleaned)
    cleaned = re.sub(r"<sup>\s*</sup>", "", cleaned, flags=re.I)
    # MinerU occasionally OCRs the suffix of "previously" as an isolated math y
    # before a superscript citation. Remove that orphan only after the citation.
    cleaned = re.sub(r"\$\s*\\mathrm\s*\{\s*[yY]\s*\}\s*\$", "", cleaned)
    return normalize_space(cleaned), count


def _remove_html_reference_columns(text: str) -> tuple[str, int]:
    """Remove only citation columns from HTML tables, preserving data and units."""
    if "<table" not in text.lower():
        return text, 0
    row_pattern = re.compile(r"(<tr\b[^>]*>)(.*?)(</tr>)", re.I | re.S)
    cell_pattern = re.compile(r"<t[dh]\b[^>]*>.*?</t[dh]>", re.I | re.S)
    rows = list(row_pattern.finditer(text))
    if not rows:
        return text, 0
    header_cells = cell_pattern.findall(rows[0].group(2))
    reference_indices: list[int] = []
    for index, cell in enumerate(header_cells):
        label = normalize_space(re.sub(r"<[^>]+>", " ", cell)).lower().rstrip(".:")
        if label in {"ref", "refs", "reference", "references", "citation", "citations"}:
            reference_indices.append(index)
    if not reference_indices:
        return text, 0
    removed = 0

    def rewrite_row(match: re.Match[str]) -> str:
        nonlocal removed
        cells = cell_pattern.findall(match.group(2))
        if not cells:
            return match.group(0)
        for index in reversed(reference_indices):
            if index < len(cells):
                cells.pop(index)
                removed += 1
        return match.group(1) + "".join(cells) + match.group(3)

    return row_pattern.sub(rewrite_row, text), removed


def _looks_like_supplementary_contents(text: str) -> bool:
    """Detect a flattened SI table of contents even when MinerU emits no heading."""
    if len(text) < 280:
        return False
    numbered_entries = re.findall(r"(?:^|\s)\d+(?:\.\d+){0,3}\.?(?=\s+[A-Z])", text)
    page_trails = re.findall(r"(?:\.{2,}|\s)\s*\d{1,3}(?=\s|$)", text)
    section_terms = sum(
        term in text.lower() for term in (
            "overview", "experimental", "methods", "characterization",
            "supplementary", "reference", "table", "figure",
        )
    )
    return len(numbered_entries) >= 8 and len(page_trails) >= 5 and section_terms >= 2


def clean_document(
    document: ParsedDocument,
    remove_inline_citations: bool = True,
    document_role: str = "main",
) -> tuple[ParsedDocument, CleaningReport]:
    if document_role not in {"main", "supplementary"}:
        raise ValueError("document_role must be 'main' or 'supplementary'")
    supplementary = document_role == "supplementary"
    report = CleaningReport(source_units=len(document.units))
    output: list[TextUnit] = []
    # SI files are themselves scientific body content.  Waiting for an
    # Introduction/Abstract heading deletes experimental SI that starts with
    # Supporting Information, a contents page, or Supplementary Notes.
    body_started = supplementary
    in_reference_region = False
    in_plain_backmatter = False
    in_contents_region = False
    supplementary_body_seen = False
    scientific_body_seen = False
    biography_continuation = 0
    current_path: list[str] = []
    inferred_reference_starts = _inferred_reference_starts(document.units)
    biography_orders = {
        unit.order
        for unit in document.units
        if _looks_like_author_biography(normalize_space(unit.raw_text))
    }
    # Some two-column publisher layouts interleave biography sidebars with the
    # Introduction. MinerU can split the end of a biography into a very short,
    # lower-case fragment one or two units after its main paragraph. Mark only
    # these tightly constrained fragments; longer scientific prose is retained.
    biography_fragment_orders: set[int] = set()
    for index, unit in enumerate(document.units):
        value = normalize_space(unit.raw_text)
        if (
            unit.kind == "paragraph"
            and 1 <= len(value) <= 180
            and value[:1].islower()
            and any(
                previous.order in biography_orders
                for previous in document.units[max(0, index - 2):index]
            )
        ):
            biography_fragment_orders.add(unit.order)

    def record(unit: TextUnit, reason: str) -> None:
        if len(report.removed_samples) < 200:
            report.removed_samples.append(
                {
                    "order": unit.order,
                    "page": unit.page,
                    "reason": reason,
                    "text": unit.raw_text[:500],
                }
            )

    for unit in document.units:
        normalized = normalize_space(unit.raw_text)
        key = _heading_key(unit.raw_text) if unit.kind == "heading" else ""
        lower = normalized.lower()
        extended_data_start = bool(EXTENDED_DATA_START.match(normalized))
        body_resume = unit.kind == "heading" and key in BODY_RESUME_HEADINGS
        substantial_abstract_unit = bool(
            document.abstract
            and len(normalized) >= 80
            and normalized in document.abstract
        )
        if (
            re.match(r"^abstract\s*[:.\-—]", normalized, re.I)
            or (unit.kind == "heading" and key in BODY_START | BODY_RESUME_HEADINGS)
        ):
            scientific_body_seen = True

        # SI is indexed for reusable experimental knowledge. Images and their
        # captions are expensive noise, while tables, formulas, quantities and
        # experimental prose remain valuable and are deliberately retained.
        if supplementary and _is_si_visual_noise(unit, normalized):
            report.removed_visual_units += 1
            record(unit, "supplementary_visual_noise")
            continue

        publisher_prefix = bool(re.match(
            r"^(?:cite this|keywords?|key words?|article recommendations?)\s*[:：]",
            normalized,
            re.I,
        ))
        if supplementary and unit.kind == "heading" and re.match(
            r"^\d+(?:\.\d+)*\.?\s+\S", normalized,
        ):
            supplementary_body_seen = True
        if (
            supplementary and not supplementary_body_seen
            and _looks_like_supplementary_contents(normalized)
        ):
            in_contents_region = True
            report.removed_front_matter += 1
            record(unit, "flattened_supplementary_table_of_contents")
            continue
        if (
            key in PUBLISHER_NOISE or lower in PUBLISHER_NOISE or publisher_prefix
            or PUBLISHER_NAVIGATION_LINE.match(normalized)
        ):
            if key in {"contents", "table of contents", "目录"}:
                in_contents_region = True
            report.removed_front_matter += 1
            record(unit, "publisher_navigation_or_contents")
            continue

        if not scientific_body_seen and _looks_like_author_list(normalized):
            report.removed_author_lines += 1
            record(unit, "front_page_author_list")
            continue

        if in_contents_region:
            actual_body_heading = bool(
                unit.kind == "heading"
                and (
                    key in BODY_START
                    or (supplementary and key in {
                        "supplementary text", "supplementary notes", "supplementary methods", "materials",
                        "experimental", "experimental details", "methods",
                    })
                    # Many publishers label the first real SI section as
                    # “Supplementary Note 1.…”.  It is a body heading, not
                    # a continuation of the preceding table of contents.
                    or (
                        supplementary
                        and re.match(
                            r"^supplementary\s+(?:note|notes|method|methods|text)\s+\d+\b",
                            normalized,
                            re.I,
                        )
                    )
                    or re.match(r"^1(?:\.0+)?[.)]?\s+", normalized, re.I)
                    or re.match(r"^1\.\s*[A-Za-z\u4e00-\u9fff]", normalized)
                )
            )
            if actual_body_heading:
                in_contents_region = False
            else:
                report.removed_front_matter += 1
                record(unit, "table_of_contents_content")
                continue

        if body_resume or extended_data_start:
            in_reference_region = False
            in_plain_backmatter = False
            body_started = True

        # Nature exports often place Received/Accepted metadata between the
        # title and an unheaded abstract. A previous back-matter false positive
        # must never suppress a paragraph that the parser identified as the
        # document abstract.
        if substantial_abstract_unit:
            body_started = True
            in_reference_region = False
            in_plain_backmatter = False

        if unit.order in inferred_reference_starts:
            in_reference_region = True

        if unit.kind == "heading" and (key in REFERENCE_HEADINGS or key in ONLINE_HEADINGS):
            in_reference_region = True
            report.removed_reference_units += 1
            record(unit, "online_content_heading" if key in ONLINE_HEADINGS else "reference_heading")
            continue
        if lower.startswith("online content"):
            in_reference_region = True
            report.removed_reference_units += 1
            record(unit, "online_content_transition")
            continue

        if _looks_like_reference_entry(normalized):
            report.removed_reference_units += 1
            record(unit, "numbered_reference_entry")
            continue

        plain_back_reason = _plain_back_reason(normalized)
        # Main articles often include an ordinary sentence such as
        # "Supporting information for this article is given via a link...".
        # That is a publisher link notice, not a back-matter section heading;
        # entering back-matter mode here would discard the abstract and all
        # subsequent Results/Methods content. Only a standalone heading (or
        # exact standalone label) can start this section.
        if (
            plain_back_reason in {"supplementary_information", "supporting_information"}
            and unit.kind != "heading"
            and lower not in {"supporting information", "supplementary information"}
        ):
            plain_back_reason = None
        if plain_back_reason:
            if supplementary and plain_back_reason in {
                "supplementary_information", "supporting_information",
            }:
                # This is the SI cover heading, not the start of back matter.
                continue
            # Publication dates are singleton publisher metadata. In Nature
            # PDFs they appear before the abstract, so treating them as a
            # persistent back-matter region deletes the entire article body.
            if plain_back_reason != "publication_dates":
                in_plain_backmatter = True
            report.removed_back_sections += 1
            record(unit, plain_back_reason)
            continue

        if unit.kind == "heading" and key in BACK_SECTIONS:
            if supplementary and key in {"supporting information", "supplementary information"}:
                continue
            in_plain_backmatter = True
            report.removed_back_sections += 1
            record(unit, "excluded_back_section")
            continue

        if in_reference_region or in_plain_backmatter:
            if unit.kind in {"paragraph", "caption"} and _looks_like_caption_continuation(unit.raw_text):
                warning = "Recovered a scientific caption that MinerU placed inside a reference/back-matter region."
                if warning not in report.warnings:
                    report.warnings.append(warning)
            else:
                if in_reference_region:
                    report.removed_reference_units += 1
                    reason = "reference_or_online_content"
                else:
                    report.removed_back_sections += 1
                    reason = "excluded_back_section_content"
                record(unit, reason)
                continue

        if unit.order in biography_orders:
            biography_continuation = 1
            report.removed_author_lines += 1
            record(unit, "author_biography")
            continue
        if unit.order in biography_fragment_orders:
            report.removed_author_lines += 1
            record(unit, "author_biography_fragment")
            continue
        if biography_continuation > 0:
            if _looks_like_biography_continuation(normalized):
                biography_continuation -= 1
                report.removed_author_lines += 1
                record(unit, "author_biography_continuation")
                continue
            biography_continuation = 0

        # Author/affiliation heuristics are only safe in the front matter.
        # Applying words such as "University", "Institute", or a URL across
        # the scientific body deleted legitimate review text and figure
        # captions.  Confirmed author sections are already handled above by
        # the back-matter state machine.
        if (
            not body_started
            and unit.kind != "heading"
            and _looks_like_author_metadata(unit.raw_text)
        ):
            report.removed_author_lines += 1
            record(unit, "author_or_affiliation")
            continue

        if unit.kind == "heading" and key in BODY_START:
            body_started = True
        if re.match(r"^abstract\s*[:.\-—]", normalized, re.I):
            body_started = True
        if (
            not body_started
            and unit.kind != "heading"
            and document.abstract
            and len(normalized) >= 80
            and normalized in document.abstract
        ):
            body_started = True
        if not body_started and unit.kind != "heading":
            if not substantial_abstract_unit:
                report.removed_front_matter += 1
                record(unit, "front_matter")
                continue

        if unit.kind == "heading":
            level = max(1, unit.heading_level or 1)
            current_path = current_path[: level - 1] + [unit.raw_text]

        copied = copy.deepcopy(unit)
        copied.section_path = list(current_path)
        if remove_inline_citations:
            without_ref_columns, table_removed = _remove_html_reference_columns(copied.raw_text)
            cleaned, removed = _remove_inline_citations(without_ref_columns)
            removed += table_removed
        else:
            cleaned, removed = normalize_space(copied.raw_text), 0
        if supplementary:
            cleaned = _strip_si_visual_references(cleaned)
        copied.clean_text = cleaned
        report.removed_inline_citations += removed
        if copied.kind != "heading" and len(cleaned) < 2:
            continue
        copied.order = len(output)
        output.append(copied)

    report.kept_units = len(output)
    nonempty_source_units = sum(bool(normalize_space(unit.raw_text)) for unit in document.units)
    retention_ratio = len(output) / nonempty_source_units if nonempty_source_units else 1.0
    if nonempty_source_units >= 20 and retention_ratio < 0.20:
        report.warnings.append(
            f"Only {retention_ratio:.1%} of non-empty units were retained; "
            "possible catastrophic over-cleaning requires review."
        )
    if not document.abstract and not supplementary:
        report.warnings.append(
            "No explicit abstract was detected; abstract-guided chunking will fall back to section/title anchors."
        )
    if not supplementary and not any(
        _heading_key(unit.raw_text) in {"introduction", "background"}
        for unit in document.units
        if unit.kind == "heading"
    ):
        report.warnings.append(
            "No Introduction/Background heading was detected; front-matter removal requires manual review."
        )
    cleaned_document = copy.deepcopy(document)
    cleaned_document.units = output
    return cleaned_document, report
