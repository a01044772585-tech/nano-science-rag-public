from __future__ import annotations

import argparse
import json
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path

@dataclass(frozen=True)
class PageProfile:
    page: int
    native_chars: int
    printable_ratio: float
    replacement_ratio: float
    method: str


def _profile_text(text: str, page: int) -> PageProfile:
    normalized = "".join(character for character in text if not character.isspace())
    count = len(normalized)
    printable = sum(character.isprintable() for character in normalized)
    replacement = sum(
        character == "\ufffd" or unicodedata.category(character) == "Cs"
        for character in normalized
    )
    printable_ratio = printable / count if count else 0.0
    replacement_ratio = replacement / count if count else 1.0
    # A low threshold preserves born-digital figure/caption pages. Truly
    # scanned pages normally expose no native characters at all.
    usable_native_text = (
        count >= 40 and printable_ratio >= 0.92 and replacement_ratio <= 0.03
    )
    return PageProfile(
        page=page, native_chars=count,
        printable_ratio=round(printable_ratio, 4),
        replacement_ratio=round(replacement_ratio, 4),
        method="txt" if usable_native_text else "ocr",
    )


def analyze_pdf(pdf_path: str | Path) -> dict:
    from pypdf import PdfReader

    source = Path(pdf_path).resolve()
    reader = PdfReader(source)
    profiles: list[PageProfile] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        profiles.append(_profile_text(text, page_number))

    # Smooth only an isolated low-text page surrounded by strong text pages.
    # This avoids needless OCR for a nearly blank separator while retaining OCR
    # for runs of scans or image-only experimental pages.
    smoothed = list(profiles)
    for index in range(1, len(profiles) - 1):
        current, before, after = profiles[index], profiles[index - 1], profiles[index + 1]
        if (
            current.method == "ocr" and current.native_chars > 0
            and before.method == after.method == "txt"
            and before.native_chars >= 200 and after.native_chars >= 200
        ):
            smoothed[index] = PageProfile(
                page=current.page, native_chars=current.native_chars,
                printable_ratio=current.printable_ratio,
                replacement_ratio=current.replacement_ratio, method="txt",
            )

    segments: list[dict] = []
    cursor = 0
    while cursor < len(smoothed):
        method = smoothed[cursor].method
        max_pages = 24 if method == "txt" else 4
        end = cursor
        while (
            end + 1 < len(smoothed)
            and smoothed[end + 1].method == method
            and end - cursor + 1 < max_pages
        ):
            end += 1
        group = smoothed[cursor:end + 1]
        segments.append({
            "start_page": group[0].page,
            "end_page": group[-1].page,
            "method": method,
            "mean_native_chars": round(sum(item.native_chars for item in group) / len(group), 1),
        })
        cursor = end + 1

    txt_pages = sum(item.method == "txt" for item in smoothed)
    return {
        "source_pdf": str(source),
        "page_count": len(smoothed),
        "txt_page_count": txt_pages,
        "ocr_page_count": len(smoothed) - txt_pages,
        "mean_native_chars": round(
            sum(item.native_chars for item in smoothed) / max(1, len(smoothed)), 1,
        ),
        "profiles": [asdict(item) for item in smoothed],
        "segments": segments,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    report = analyze_pdf(args.pdf)
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "profiles"}, ensure_ascii=False))


if __name__ == "__main__":
    main()
