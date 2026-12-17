from __future__ import annotations

import csv
import copy
import html
import json
import re
import shutil
from dataclasses import asdict
from pathlib import Path

from .cleaner import clean_document
from .doi_context import (
    doi_context_id, extract_doi, infer_document_role, infer_supplement_subtype,
    normalize_doi,
)
from .mineru_adapter import MinerUResult, run_mineru
from .models import ParsedDocument
from .parser import parse_markdown, save_parsed
from .weak_guided_chunking import WeakGuidedConfig, weak_guided_chunk


PIPELINE_VERSION = "2.6.9"


# Visual assets are deliberately not part of the text RAG corpus. The pipeline
# retains words extracted from the PDF (including table text and experimental
# conditions), but never needs rendered figures, charts, or layout previews.
_MARKDOWN_IMAGE = re.compile(r"!\[[^\]]*\]\([^\)]*\)")
_HTML_IMAGE = re.compile(r"<img\b[^>]*>", re.IGNORECASE)


def _remove_visual_artifacts(root: Path) -> dict[str, int]:
    """Remove generated visual copies under one stage-one result only.

    This intentionally never touches the original PDF. Markdown, content lists,
    page mapping, and chunks remain in place. Symlinks are skipped so this
    cannot escape the named output directory.
    """
    safe_root = root.resolve()
    removed_files = 0
    removed_bytes = 0
    for asset_dir in list(safe_root.rglob("images")):
        if not asset_dir.is_dir() or asset_dir.is_symlink():
            continue
        try:
            asset_dir.resolve().relative_to(safe_root)
        except ValueError:
            continue
        for child in asset_dir.rglob("*"):
            if child.is_file() and not child.is_symlink():
                removed_files += 1
                removed_bytes += child.stat().st_size
        shutil.rmtree(asset_dir)
    for pattern in ("*_layout.pdf", "*_span.pdf"):
        for preview in safe_root.rglob(pattern):
            if preview.is_file() and not preview.is_symlink():
                removed_files += 1
                removed_bytes += preview.stat().st_size
                preview.unlink()
    return {"removed_files": removed_files, "removed_bytes": removed_bytes}


def _remove_inline_visual_references(markdown_path: Path) -> int:
    """Drop embedded image tags while preserving surrounding scientific prose."""
    text = markdown_path.read_text(encoding="utf-8", errors="replace")
    cleaned = _HTML_IMAGE.sub("", _MARKDOWN_IMAGE.sub("", text))
    if cleaned == text:
        return 0
    markdown_path.write_text(cleaned, encoding="utf-8")
    return 1


def _write_document_markdown(document: ParsedDocument, destination: Path) -> None:
    lines: list[str] = []
    current_page: int | None = None
    for unit in document.units:
        if unit.page is not None and unit.page != current_page:
            current_page = unit.page
            lines.extend([f"<!-- page: {current_page} -->", ""])
        text = unit.clean_text or unit.raw_text
        if unit.kind == "heading":
            lines.append(f"{'#' * max(1, unit.heading_level or 1)} {text}")
        elif unit.kind == "caption":
            lines.append(f"> **Caption:** {text}")
        else:
            lines.append(text)
        lines.append("")
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text("\n".join(lines), encoding="utf-8")


def _write_json(path: Path, payload) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _copy_if_different(source: str | Path, destination: str | Path) -> None:
    source_path = Path(source).resolve()
    destination_path = Path(destination).resolve()
    if source_path != destination_path:
        shutil.copy2(source_path, destination_path)


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def _audit_html_clean(
    title: str,
    config: WeakGuidedConfig,
    sentences,
    decisions,
    chunks,
    destination: Path,
) -> None:
    sentence_by_id = {sentence.sentence_id: sentence for sentence in sentences}
    rows: list[str] = []
    for decision in decisions:
        left = sentence_by_id[decision.left_sentence_id]
        right = sentence_by_id[decision.right_sentence_id]
        css = "split" if decision.actual_split else ("candidate" if decision.candidate else "")
        rows.append(
            f"<tr class='{css}'><td>{decision.boundary_index}</td>"
            f"<td>{decision.semantic_change:.3f}</td><td>{decision.function_change:.3f}</td>"
            f"<td>{decision.paragraph_boundary}</td><td>{decision.heading_change}</td>"
            f"<td>{decision.object_change}</td><td><strong>{decision.total_score:.3f}</strong></td>"
            f"<td>{decision.current_block_tokens}</td>"
            f"<td>{'是' if decision.actual_split else '否'}</td>"
            f"<td>{html.escape(decision.split_reason or '—')}</td>"
            f"<td>{html.escape(left.clean_text[-180:])}</td>"
            f"<td>{html.escape(right.clean_text[:180])}</td></tr>"
        )

    cards: list[str] = []
    for chunk in chunks:
        cards.append(
            f"<article><h3>{html.escape(chunk.chunk_id)} · {chunk.token_count} tokens · "
            f"{html.escape('/'.join(chunk.dominant_functions) or '未分类')}</h3>"
            f"<p class='meta'>页 {chunk.page_start}–{chunk.page_end} · "
            f"章节：{html.escape(' > '.join(chunk.section_path) or '未识别')} · "
            f"起点：{html.escape(chunk.start_reason or '—')} · "
            f"终点：{html.escape(chunk.end_reason or '—')}</p>"
            f"<p>{html.escape(chunk.text_clean)}</p></article>"
        )

    w = config.weights
    destination.write_text(
        f"""<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>
<title>弱引导切片审计 - {html.escape(title)}</title><style>
body{{font-family:Arial,'Microsoft YaHei',sans-serif;max-width:1500px;margin:28px auto;padding:0 20px;color:#162633;background:#f3f6f8}}
h1,h2,h3{{color:#174c61}}.panel,article,section{{background:#fff;border:1px solid #d7e0e5;border-radius:10px;padding:14px;margin:12px 0}}
table{{border-collapse:collapse;width:100%;font-size:12px;background:#fff}}th,td{{border:1px solid #dbe3e7;padding:6px;vertical-align:top}}
th{{position:sticky;top:0;background:#e9f0f3}}tr.candidate{{background:#fff9e5}}tr.split{{background:#e4f4e9}}
.meta{{color:#627482;font-size:12px}}p{{line-height:1.6}}</style></head><body>
<h1>{html.escape(title)}</h1><div class='panel'>
<p><strong>边界公式：</strong>Bᵢ = {w.semantic}(1−cos) + {w.function}D(vᵢ,vᵢ₊₁) + {w.paragraph}I段落 + {w.heading}I标题 + {w.object}I对象</p>
<p>阈值 {config.threshold}；块最小 {config.chunk_min_tokens} tokens；块软上限 {config.chunk_max_tokens} tokens。</p>
<p>句子 {len(sentences)} · 候选边界 {sum(d.candidate for d in decisions)} · 实际切分 {sum(d.actual_split for d in decisions)} · 单层块 {len(chunks)}</p></div>
<h2>逐边界分数</h2><table><thead><tr><th>i</th><th>语义</th><th>功能</th><th>段落</th><th>标题</th><th>对象</th><th>Bᵢ</th><th>当前块 tokens</th><th>切分</th><th>原因</th><th>左句</th><th>右句</th></tr></thead>
<tbody>{''.join(rows)}</tbody></table><h2>单层弱指导块</h2>{''.join(cards)}</body></html>""",
        encoding="utf-8",
    )


def run_stage1_from_markdown(
    markdown_path: str | Path,
    output_dir: str | Path,
    source_pdf: str | Path | None = None,
    config: WeakGuidedConfig | None = None,
    mineru_result: MinerUResult | None = None,
    remove_inline_citations: bool = True,
    doi: str | None = None,
    document_role: str = "auto",
    context_title: str | None = None,
    context_guidance: str | None = None,
) -> dict:
    cfg = config or WeakGuidedConfig()
    cfg.validate()
    source_md = Path(markdown_path).resolve()
    root = Path(output_dir).resolve()
    root.mkdir(parents=True, exist_ok=True)
    for legacy_name in ("06_parent_chunks.json", "06_child_chunks.json", "06_child_chunks.csv"):
        legacy_path = root / legacy_name
        if legacy_path.exists():
            legacy_path.unlink()
    canonical_raw = root / "01_mineru_raw.md"
    if source_md != canonical_raw:
        shutil.copy2(source_md, canonical_raw)
    # Do not copy MinerU's raster figures into a text-only RAG result. Remove
    # legacy copies during a re-run as well, so the storage policy converges.
    visual_cleanup = _remove_visual_artifacts(root)
    inline_visual_references_removed = _remove_inline_visual_references(canonical_raw)
    sibling_content = sorted(source_md.parent.glob("*_content_list_v2.json")) or sorted(source_md.parent.glob("*_content_list.json"))
    sibling_middle = sorted(source_md.parent.glob("*_middle.json"))
    if sibling_content:
        _copy_if_different(sibling_content[0], root / "01_mineru_content_list.json")
    if sibling_middle:
        _copy_if_different(sibling_middle[0], root / "01_mineru_middle.json")
    if mineru_result:
        if mineru_result.content_list_path and Path(mineru_result.content_list_path).exists():
            _copy_if_different(mineru_result.content_list_path, root / "01_mineru_content_list.json")
        if mineru_result.middle_json_path and Path(mineru_result.middle_json_path).exists():
            _copy_if_different(mineru_result.middle_json_path, root / "01_mineru_middle.json")
    from .source_text_repair import repair_source
    source_text=canonical_raw.read_text(encoding='utf-8')
    recovery_manifest=root/'01_native_recovery.json'
    if recovery_manifest.exists():
        import hashlib
        recovery=json.loads(recovery_manifest.read_text(encoding='utf-8'))
        recovered_path=root/'01_native_recovered.md'
        recovery_is_evidence_safe = (
            recovery.get('numeric_multiset_equal') is True
            and recovery.get('scientific_token_multiset_equal') is True
            and float(recovery.get('ordered_word_coverage', 0)) >= .995
        )
        if source_pdf and recovered_path.exists() and recovery_is_evidence_safe and recovery.get('pdf_sha256')==hashlib.sha256(Path(source_pdf).read_bytes()).hexdigest() and recovery.get('text_sha256')==hashlib.sha256(recovered_path.read_bytes()).hexdigest():
            source_text=recovered_path.read_text(encoding='utf-8')
    repaired_source, source_repairs = repair_source(source_text, source_pdf)
    _write_json(root / '01_source_text_repairs.json', source_repairs)
    document = parse_markdown(canonical_raw, text=repaired_source, backend="mineru-markdown-v1")
    if source_pdf:
        document.source_path = str(Path(source_pdf).resolve())
    lead_text = "\n".join(unit.raw_text for unit in document.units[:20])
    role = (
        infer_document_role(source_pdf or source_md, document.title, lead_text)
        if document_role == "auto" else document_role
    )
    if role not in {"main", "supplementary"}:
        raise ValueError("document_role must be auto, main, or supplementary")
    subtype_lead = "\n".join(unit.raw_text for unit in document.units[:80])
    document_subtype = (
        infer_supplement_subtype(document.title, subtype_lead)
        if role == "supplementary" else "main_article"
    )
    database_eligible = document_subtype in {"main_article", "scientific_supplement"}
    from .ingest_quality import own_doi, verified_identity
    verified = verified_identity(document.title, source_pdf)
    normalized_doi = normalize_doi(doi) or own_doi(
        canonical_raw.read_text(encoding="utf-8", errors="ignore"),
        str(source_pdf or ""),
    )
    bundle_title = (context_title or document.title).strip()
    if verified and not doi:
        normalized_doi = verified['doi']
        bundle_title = verified['title']
    if verified and normalized_doi == verified['doi']:
        document.title = verified['title']
    context_id = doi_context_id(normalized_doi, document.document_id)
    document.metadata.update({
        "doi": normalized_doi, "context_id": context_id,
        "document_role": role, "document_subtype": document_subtype,
        "database_eligible": database_eligible, "context_title": bundle_title,
    })
    save_parsed(document, root / "01_mineru_parsed.json")
    cleaned, cleaning_report = clean_document(
        document, remove_inline_citations=remove_inline_citations, document_role=role,
    )
    _write_document_markdown(cleaned, root / "02_clean.md")
    save_parsed(cleaned, root / "02_clean.json")
    _write_json(root / "02_cleaning_report.json", asdict(cleaning_report))
    source_unit_count = max(1, cleaning_report.source_units)
    front_matter_ratio = cleaning_report.removed_front_matter / source_unit_count
    retention_ratio = cleaning_report.kept_units / source_unit_count
    quality_warnings: list[str] = []
    if database_eligible and role == "supplementary" and cleaning_report.source_units >= 20:
        # SI files are often dominated by tables, captions, numbered recipes or
        # instrument listings.  Those layouts can resemble front matter to the
        # heuristic cleaner even though they contain the most valuable evidence.
        # A suspicious result must therefore fall back to the parsed source
        # instead of aborting the whole import.  The warning remains auditable in
        # 00_summary.json while the original text, page mapping and units survive.
        fallback_reason = None
        if cleaning_report.kept_units < 8:
            fallback_reason = "fewer_than_8_scientific_units_retained"
        elif front_matter_ratio > 0.35:
            fallback_reason = "front_matter_ratio_above_35pct"
        if fallback_reason:
            quality_warnings.append(
                f"SI conservative fallback activated: {fallback_reason}; "
                "chunked the parsed source to prevent loss of scientific evidence."
            )
            cleaned = copy.deepcopy(document)
            for unit in cleaned.units:
                # Parsed units intentionally have an empty clean_text field;
                # weak_guided_chunk consumes clean_text exclusively.
                unit.clean_text = unit.raw_text.strip()
            _write_document_markdown(cleaned, root / "02_clean.md")
            save_parsed(cleaned, root / "02_clean.json")
            retention_ratio = 1.0
    guided_document = cleaned
    guidance_source = "document_abstract" if cleaned.abstract else "title_and_sections"
    if role == "supplementary" and context_guidance:
        guided_document = copy.deepcopy(cleaned)
        guided_document.abstract = context_guidance.strip()
        guidance_source = "main_document_abstract"
    sentences, decisions, chunks, abstract_segments, anchors = weak_guided_chunk(guided_document, cfg)
    # Empty output is fatal for scientific documents, but an intentionally
    # excluded publisher attachment (e.g. Nature Reporting Summary) is a
    # valid, auditable skip handled below.
    if database_eligible and (not chunks or any(not chunk.text_clean.strip() for chunk in chunks)):
        raise RuntimeError("Chunk quality gate rejected an empty SI/document result.")
    oversized_atomic_chunks = [chunk for chunk in chunks if chunk.token_count > cfg.chunk_max_tokens]
    if oversized_atomic_chunks:
        # Preserving one indivisible table cell/formula is safer than cutting
        # a chemical name, number or DOI in half.  These exceptions are made
        # visible in the audit and routed for lightweight human review; normal
        # prose remains bounded by chunk_max_tokens.
        quality_warnings.append(
            "Preserved %d unsplittable overlong atomic unit(s); review them in 07_chunk_audit.html."
            % len(oversized_atomic_chunks)
        )
    _write_json(root / "03_abstract_signatures.json", {
        "abstract": cleaned.abstract, "segments": abstract_segments, "anchors": anchors,
    })
    _write_json(root / "04_sentences.json", [sentence.to_dict() for sentence in sentences])
    _write_csv(root / "05_boundary_scores.csv", [decision.to_dict() for decision in decisions], [
        "boundary_index", "left_sentence_id", "right_sentence_id", "semantic_change", "function_change",
        "paragraph_boundary", "heading_change", "object_change", "total_score", "threshold",
        "candidate", "current_block_tokens", "actual_split", "split_reason", "left_function", "right_function",
        "left_objects", "right_objects",
    ])
    _write_json(root / "05_boundary_scores.json", [decision.to_dict() for decision in decisions])
    _write_json(root / "06_chunks.json", [chunk.to_dict() for chunk in chunks])
    _write_csv(root / "06_chunks.csv", [chunk.to_dict() for chunk in chunks], [
        "chunk_id", "document_id", "ordinal", "sentence_start", "sentence_end",
        "source_unit_start", "source_unit_end", "token_count", "char_count",
        "page_start", "page_end", "section_path", "dominant_functions", "boundary_objects",
        "start_reason", "end_reason", "previous_chunk_id", "next_chunk_id",
        "sentence_spans", "text_raw", "text_clean",
    ])
    audit_title = f"{bundle_title} [{'SI' if role == 'supplementary' else '正文'}]"
    _audit_html_clean(audit_title, cfg, sentences, decisions, chunks, root / "07_chunk_audit.html")

    # Some publisher attachments are intentionally non-scientific forms
    # (for example Nature's “Reporting Summary”).  They are correctly marked
    # database_eligible=False by infer_supplement_subtype, so an empty chunk
    # set is a safe skip rather than a failed import. Keep the audit artifacts
    # above, record the reason explicitly, and let retrieval_store skip it.
    if not chunks and not database_eligible:
        cleaning_summary = asdict(cleaning_report)
        cleaning_summary["removed_sample_count"] = len(cleaning_summary.get("removed_samples", []))
        cleaning_summary.pop("removed_samples", None)
        summary = {
            "pipeline_version": PIPELINE_VERSION,
            "stage": "pdf-to-clean-markdown-to-flat-abstract-weak-guided-chunks",
            "source_pdf": str(Path(source_pdf).resolve()) if source_pdf else None,
            "mineru": mineru_result.to_dict() if mineru_result else {"markdown_path": str(source_md), "reused": True},
            "title": cleaned.title, "abstract_detected": bool(cleaned.abstract),
            "doi": normalized_doi, "context_id": context_id,
            "document_role": role, "document_subtype": document_subtype,
            "database_eligible": False, "context_title": bundle_title,
            "guidance_source": guidance_source,
            "inline_citation_policy": "remove" if remove_inline_citations else "preserve",
            "visual_asset_policy": {
                "images_indexed": False,
                "rendered_visuals_retained": False,
                "visual_artifacts_removed": visual_cleanup,
                "inline_visual_references_removed": inline_visual_references_removed,
            },
            "quality_gate": {
                "status": "skipped_non_scientific_attachment",
                "retention_ratio": round(retention_ratio, 4),
                "front_matter_ratio": round(front_matter_ratio, 4),
                "warnings": [
                    "No scientific chunks retained; attachment classified as a non-scientific publisher form and skipped safely."
                ],
                "empty_chunk_count": 0,
                "max_chunk_tokens": 0,
            },
            "cleaning": cleaning_summary, "config": cfg.to_dict(),
            "sentence_count": len(sentences), "boundary_count": len(decisions),
            "candidate_boundary_count": sum(decision.candidate for decision in decisions),
            "actual_boundary_count": sum(decision.actual_split for decision in decisions),
            "chunk_count": 0,
            "chunk_schema_version": "flat-weak-guided-doi-context-v2",
            "ner_alignment": {
                "span_text": "text_clean",
                "offset_convention": "zero-based half-open [start, end)",
                "source_mapping": "sentence_spans",
                "entity_key_recommendation": ["context_id", "document_id", "chunk_id", "clean_start", "clean_end"],
            },
            "outputs": {
                "raw_markdown": str(root / "01_mineru_raw.md"),
                "clean_markdown": str(root / "02_clean.md"),
                "boundary_scores": str(root / "05_boundary_scores.csv"),
                "chunks": str(root / "06_chunks.json"),
                "audit_html": str(root / "07_chunk_audit.html"),
            },
        }
        _write_json(root / "00_summary.json", summary)
        return summary

    cleaning_summary = asdict(cleaning_report)
    cleaning_summary["removed_sample_count"] = len(cleaning_summary.get("removed_samples", []))
    cleaning_summary.pop("removed_samples", None)
    summary = {
        "pipeline_version": PIPELINE_VERSION,
        "stage": "pdf-to-clean-markdown-to-flat-abstract-weak-guided-chunks",
        "source_pdf": str(Path(source_pdf).resolve()) if source_pdf else None,
        "mineru": mineru_result.to_dict() if mineru_result else {"markdown_path": str(source_md), "reused": True},
        "title": cleaned.title, "abstract_detected": bool(cleaned.abstract),
        "doi": normalized_doi, "context_id": context_id,
        "document_role": role, "document_subtype": document_subtype,
        "database_eligible": database_eligible, "context_title": bundle_title,
        "guidance_source": guidance_source,
        "inline_citation_policy": "remove" if remove_inline_citations else "preserve",
        "visual_asset_policy": {
            "images_indexed": False,
            "rendered_visuals_retained": False,
            "visual_artifacts_removed": visual_cleanup,
            "inline_visual_references_removed": inline_visual_references_removed,
        },
        "quality_gate": {
            "status": "passed_with_conservative_fallback" if quality_warnings else "passed",
            "retention_ratio": round(retention_ratio, 4),
            "front_matter_ratio": round(front_matter_ratio, 4),
            "warnings": quality_warnings,
            "empty_chunk_count": 0,
            "max_chunk_tokens": max(chunk.token_count for chunk in chunks),
        },
        "cleaning": cleaning_summary, "config": cfg.to_dict(),
        "sentence_count": len(sentences), "boundary_count": len(decisions),
        "candidate_boundary_count": sum(decision.candidate for decision in decisions),
        "actual_boundary_count": sum(decision.actual_split for decision in decisions),
        "chunk_count": len(chunks),
        "chunk_schema_version": "flat-weak-guided-doi-context-v2",
        "ner_alignment": {
            "span_text": "text_clean",
            "offset_convention": "zero-based half-open [start, end)",
            "source_mapping": "sentence_spans",
            "entity_key_recommendation": ["context_id", "document_id", "chunk_id", "clean_start", "clean_end"],
        },
        "outputs": {
            "raw_markdown": str((root / "01_mineru_raw.md").resolve()),
            "clean_markdown": str((root / "02_clean.md").resolve()),
            "boundary_scores": str((root / "05_boundary_scores.csv").resolve()),
            "chunks": str((root / "06_chunks.json").resolve()),
            "audit_html": str((root / "07_chunk_audit.html").resolve()),
        },
    }
    _write_json(root / "00_summary.json", summary)
    from .ingest_quality import improve_folder
    summary, _ = improve_folder(root, summary, [chunk.to_dict() for chunk in chunks])
    return summary


def run_stage1(
    pdf_path: str | Path,
    output_dir: str | Path,
    project_root: str | Path,
    config: WeakGuidedConfig | None = None,
    mineru_backend: str = "pipeline",
    mineru_method: str = "auto",
    reuse_mineru: bool = True,
    remove_inline_citations: bool = True,
    doi: str | None = None,
    document_role: str = "auto",
    context_title: str | None = None,
    context_guidance: str | None = None,
) -> dict:
    root = Path(output_dir).resolve()
    mineru_root = root / "mineru_output"
    result = run_mineru(
        pdf_path, mineru_root, project_root=project_root, backend=mineru_backend,
        method=mineru_method, reuse=reuse_mineru,
    )
    return run_stage1_from_markdown(
        result.markdown_path, root, source_pdf=pdf_path, config=config, mineru_result=result,
        remove_inline_citations=remove_inline_citations,
        doi=doi, document_role=document_role, context_title=context_title,
        context_guidance=context_guidance,
    )
