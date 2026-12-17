from __future__ import annotations

import csv
import html
import json
from dataclasses import asdict
from pathlib import Path

from .chunker import ChunkingConfig, build_chunks
from .cleaner import clean_document
from .database import connect, store_document
from .models import ChildChunk, ParsedDocument
from .parser import parse_document, save_parsed


def _write_markdown(document: ParsedDocument, destination: Path, cleaned: bool) -> None:
    lines: list[str] = []
    current_page: int | None = None
    for unit in document.units:
        if unit.page is not None and unit.page != current_page:
            current_page = unit.page
            lines.append(f"<!-- page: {current_page} -->")
            lines.append("")
        text = unit.clean_text if cleaned else unit.raw_text
        if unit.kind == "heading":
            lines.append(f"{'#' * max(1, unit.heading_level or 1)} {text or unit.raw_text}")
        elif unit.kind == "caption":
            lines.append(f"> **Caption:** {text}")
        else:
            lines.append(text)
        lines.append("")
    destination.write_text("\n".join(lines), encoding="utf-8")


def _write_chunk_csv(children: list[ChildChunk], destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=[
            "child_id", "parent_id", "version", "ordinal", "section", "page_start", "page_end",
            "token_count", "abstract_role", "has_anaphora", "text_clean",
        ])
        writer.writeheader()
        for child in children:
            writer.writerow({
                "child_id": child.child_id, "parent_id": child.parent_id,
                "version": child.version, "ordinal": child.ordinal,
                "section": " > ".join(child.section_path), "page_start": child.page_start,
                "page_end": child.page_end, "token_count": child.token_count,
                "abstract_role": child.abstract_role, "has_anaphora": child.has_anaphora,
                "text_clean": child.text_clean,
            })


def _write_audit_html(document: ParsedDocument, strategy_children: dict[str, list[ChildChunk]], destination: Path) -> None:
    cards = []
    for strategy, children in strategy_children.items():
        samples = []
        for child in children:
            role_scores = ", ".join(f"{k}:{v:.2f}" for k, v in sorted(child.role_scores.items(), key=lambda x: x[1], reverse=True)[:3])
            samples.append(
                f"<article><h4>{html.escape(child.child_id)} · {child.token_count} tokens · {html.escape(child.abstract_role)}</h4>"
                f"<p class='meta'>{html.escape(' > '.join(child.section_path))} · pages {child.page_start}-{child.page_end} · {html.escape(role_scores)}</p>"
                f"<p>{html.escape(child.text_clean)}</p></article>"
            )
        cards.append(f"<section><h2>{html.escape(strategy)} ({len(children)} children)</h2>{''.join(samples)}</section>")
    destination.write_text(f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>Chunk audit - {html.escape(document.title)}</title><style>
body{{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1180px;margin:32px auto;padding:0 20px;color:#1f2937;background:#f6f8fb}}
article{{background:white;border:1px solid #dbe2ea;border-radius:10px;padding:14px 18px;margin:12px 0;box-shadow:0 1px 3px #00000010}}
h1,h2{{color:#173b57}} .meta{{color:#5b6875;font-size:13px}} p{{line-height:1.65}}</style></head>
<body><h1>{html.escape(document.title)}</h1><p>Parser: {html.escape(document.parser_backend)}</p>{''.join(cards)}</body></html>""", encoding="utf-8")


def ingest_file(
    source: str | Path,
    db_path: str | Path,
    parsed_dir: str | Path,
    reports_dir: str | Path,
    parser_backend: str = "auto",
    strategies: tuple[str, ...] = ("fixed", "structure", "abstract_guided"),
    config: ChunkingConfig | None = None,
) -> dict:
    path = Path(source)
    parsed_output = Path(parsed_dir)
    report_output = Path(reports_dir)
    parsed_output.mkdir(parents=True, exist_ok=True)
    report_output.mkdir(parents=True, exist_ok=True)
    parsed = parse_document(path, backend=parser_backend)
    save_parsed(parsed, parsed_output / f"{path.stem}.raw.json")
    _write_markdown(parsed, parsed_output / f"{path.stem}.raw.md", cleaned=False)
    cleaned, cleaning_report = clean_document(parsed)
    save_parsed(cleaned, parsed_output / f"{path.stem}.clean.json")
    _write_markdown(cleaned, parsed_output / f"{path.stem}.clean.md", cleaned=True)

    connection = connect(db_path)
    strategy_children: dict[str, list[ChildChunk]] = {}
    counts: dict[str, dict[str, int]] = {}
    try:
        for strategy in strategies:
            parents, children, abstract_segments = build_chunks(cleaned, strategy, config)
            store_document(connection, cleaned, cleaning_report, parents, children, abstract_segments)
            strategy_children[strategy] = children
            counts[strategy] = {"parents": len(parents), "children": len(children)}
            _write_chunk_csv(children, report_output / f"{path.stem}.{strategy}.chunks.csv")
    finally:
        connection.close()
    _write_audit_html(cleaned, strategy_children, report_output / f"{path.stem}.chunk-audit.html")
    summary = {
        "source": str(path.resolve()), "document_id": cleaned.document_id, "title": cleaned.title,
        "parser": cleaned.parser_backend, "abstract_detected": bool(cleaned.abstract),
        "cleaning": asdict(cleaning_report), "strategies": counts,
        "audit_html": str((report_output / f"{path.stem}.chunk-audit.html").resolve()),
    }
    (report_output / f"{path.stem}.ingest-summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return summary


def ingest_directory(source_dir: str | Path, **kwargs) -> list[dict]:
    folder = Path(source_dir)
    files = sorted(path for path in folder.iterdir() if path.suffix.lower() in {".pdf", ".md", ".txt"})
    return [ingest_file(path, **kwargs) for path in files]
