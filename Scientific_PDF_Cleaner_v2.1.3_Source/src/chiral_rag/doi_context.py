from __future__ import annotations

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path


DOI_PATTERN = re.compile(r"10\.\d{4,9}/[-._;()/:A-Z0-9]+", re.I)
SUPPLEMENTARY_PREFIX = re.compile(
    r"^(?:(?:supporting|supplementary)\s+(?:information|material|materials)|"
    r"electronic\s+supplementary\s+information|esi)\s*(?:for|to)?\s*[:\-–—]*\s*",
    re.I,
)


def normalize_doi(value: str | None) -> str:
    if not value:
        return ""
    candidate = unicodedata.normalize("NFKC", value).strip()
    candidate = re.sub(r"^(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)", "", candidate, flags=re.I)
    match = DOI_PATTERN.search(candidate)
    if not match:
        return ""
    doi = match.group(0).rstrip(".,;:)]}>\"'").lower()
    # A DOI broken at a PDF line ending is commonly extracted as a trailing
    # hyphen.  Reject it so a later complete candidate can win.
    return "" if doi.endswith(("-", "/")) else doi


def extract_doi(*values: str | None) -> str:
    candidates: list[str] = []
    for value in values:
        if not value:
            continue
        for match in DOI_PATTERN.finditer(unicodedata.normalize("NFKC", value)):
            normalized = normalize_doi(match.group(0))
            if normalized and normalized not in candidates:
                candidates.append(normalized)
    return max(candidates, key=len, default="")


def doi_context_id(doi: str | None, document_id: str = "") -> str:
    normalized = normalize_doi(doi)
    return f"doi:{normalized}" if normalized else f"document:{document_id}"


def doi_filename_key(doi: str) -> str:
    normalized = normalize_doi(doi)
    if not normalized:
        raise ValueError("A valid DOI is required")
    return re.sub(r"[^A-Za-z0-9._-]+", "_", normalized).strip("._-")


def infer_document_role(
    source_path: str | Path | None,
    title: str = "",
    lead_text: str = "",
) -> str:
    path = Path(source_path) if source_path else None
    path_text = str(path).replace("\\", "/").casefold() if path else ""
    name = path.name.casefold() if path else ""
    normalized_title = unicodedata.normalize("NFKC", title or "").strip()
    normalized_lead = unicodedata.normalize("NFKC", lead_text[:1600])
    filename_markers = (
        "si_", "_si.", "_si_", "suppmat", "supplement", "supporting", "_sup-",
        "_suppl", "moesm", "_esm", ".sapp", "_sm.", "misc_information",
    )
    if "/si_download/" in f"/{path_text}/" or any(marker in name for marker in filename_markers):
        return "supplementary"
    # Only an SI identity statement at the start of the title or of a leading
    # standalone line is decisive. Publisher article pages commonly contain a
    # toolbar link such as "Metrics & More · Supporting Information" before
    # the abstract; that incidental link must not relabel the main article.
    identity = re.compile(
        r"^(?:(?:electronic\s+)?(?:supporting|supplementary)\s+"
        r"(?:information|materials?)|esi)\b",
        re.I,
    )
    if identity.match(normalized_title):
        return "supplementary"
    # Document identity takes priority over content.  Some publishers prepend
    # the article title (for example "Supplementary Information for …") and
    # others append it ("… — Supplementary Materials").  When the parsed
    # *title* explicitly contains a supplementary label, it is SI even if the
    # filename is generic.  Do not apply this rule to arbitrary body text:
    # a main paper can legitimately mention supporting information.
    if re.search(
        r"\b(?:supplementary|supporting)\s+(?:information|materials?)\b|"
        r"\belectronic\s+supplementary\s+information\b|\bESI\b",
        normalized_title,
        re.I,
    ):
        return "supplementary"
    for line in normalized_lead.splitlines()[:12]:
        candidate = re.sub(r"^\s*#{1,6}\s*", "", line).strip()
        if identity.match(candidate):
            return "supplementary"
    return "main"


def infer_supplement_subtype(title: str = "", lead_text: str = "") -> str:
    """Separate scientific SI from publisher forms that happen to be PDFs.

    The decision deliberately requires both a form title and multiple form-field
    markers.  A scientific SI that merely contains a data-availability or
    statistics section must not be excluded.
    """
    sample = unicodedata.normalize("NFKC", f"{title}\n{lead_text[:12000]}").casefold()
    title_markers = (
        "reporting summary",
        "reporting-summary",
        "transparent reporting form",
        "nature portfolio reporting summary",
    )
    field_markers = (
        "corresponding author(s)",
        "last updated by author(s)",
        "statistics and reproducibility",
        "software and code",
        "data collection",
        "data analysis",
        "field-specific reporting",
        "policy information about availability",
        "research sample",
        "sample definition",
    )
    if any(marker in sample for marker in title_markers):
        field_count = sum(marker in sample for marker in field_markers)
        if field_count >= 2:
            return "reporting_summary"
    return "scientific_supplement"


def normalize_context_title(title: str) -> str:
    value = unicodedata.normalize("NFKC", title or "")
    value = SUPPLEMENTARY_PREFIX.sub("", value.strip())
    value = re.sub(r"^(?:article|letter|research article)\s+", "", value, flags=re.I)
    value = re.sub(r"\b(?:supporting|supplementary)\s+(?:information|materials?)\b", " ", value, flags=re.I)
    value = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]+", " ", value).casefold()
    return re.sub(r"\s+", " ", value).strip()


def title_match_score(left: str, right: str) -> float:
    a, b = normalize_context_title(left), normalize_context_title(right)
    if not a or not b:
        return 0.0
    sequence = SequenceMatcher(None, a, b).ratio()
    left_tokens, right_tokens = set(a.split()), set(b.split())
    union = left_tokens | right_tokens
    jaccard = len(left_tokens & right_tokens) / len(union) if union else 0.0
    containment = min(len(left_tokens & right_tokens) / max(1, len(left_tokens)),
                      len(left_tokens & right_tokens) / max(1, len(right_tokens)))
    return 0.55 * sequence + 0.25 * jaccard + 0.20 * containment
