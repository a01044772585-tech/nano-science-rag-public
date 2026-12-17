from __future__ import annotations

import argparse
from pathlib import Path

from .parser import parse_pdf_pdfplumber


def extract_native_pdf_to_markdown(pdf_path: str | Path, output_path: str | Path) -> dict:
    """Extract born-digital PDF text without running the vision pipeline."""
    source = Path(pdf_path).resolve()
    output = Path(output_path).resolve()
    document = parse_pdf_pdfplumber(source)
    # Make the parser-selected scientific title the only level-1 heading.
    parts: list[str] = [f"# {document.title}"]
    current_page = None
    for unit in document.units:
        if unit.page != current_page:
            current_page = unit.page
            if current_page is not None:
                parts.append(f"<!-- page: {current_page} -->")
        value = unit.raw_text.strip()
        if not value:
            continue
        if unit.kind == "heading":
            if value == document.title or value in document.title:
                continue
            level = min(6, max(2, unit.heading_level or 2))
            parts.append(f"{'#' * level} {value}")
        else:
            parts.append(value)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    return {"source_pdf": str(source), "markdown": str(output),
            "unit_count": len(document.units), "parser_backend": document.parser_backend}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--pdf", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    print(extract_native_pdf_to_markdown(args.pdf, args.output))


if __name__ == "__main__":
    main()
