"""Low-cost, evidence-preserving checks shared by historical and new imports."""
import hashlib
import json
import re
import csv
import html
import subprocess
from pathlib import Path


def own_doi(text, source=''):
    """Only trust explicit DOI labels in front matter, never a bibliography."""
    from .doi_context import normalize_doi
    lead = re.split(r'(?im)^\s*#{0,6}\s*(?:references|bibliography)\b', text[:6000])[0]
    # An explicit front-page DOI label outranks data/repository DOI links.
    # Never choose the longest DOI from an article's availability footnote.
    front=lead[:2500]
    labeled=re.findall(r'(?im)^\s*(?:#{1,6}\s*)?DOI\s*:\s*(10\.\d{4,9}/[-._;()/:A-Z0-9]+)',front)
    labeled=list(dict.fromkeys(normalize_doi(x) for x in labeled if normalize_doi(x)))
    if len(labeled)==1:return labeled[0]
    if source:
        try:
            from .source_text_repair import pdf_pages
            pages=pdf_pages(source)
            if pages:
                labels=re.findall(r'(?im)^\s*DOI\s*:\s*(10\.\d{4,9}/[-._;()/:A-Z0-9]+)',pages[0][:2500])
                labels=list(dict.fromkeys(normalize_doi(x) for x in labels if normalize_doi(x)))
                if len(labels)==1:return labels[0]
        except (OSError,ValueError):pass
    hits = re.findall(r'(?:https?://(?:dx\.)?doi\.org/|\bdoi\s*:\s*)(10\.\d{4,9}/[-._;()/:A-Z0-9]+)', lead, re.I)
    hits = list(dict.fromkeys(normalize_doi(x) for x in hits if normalize_doi(x)))
    return hits[0] if len(hits) == 1 else ''


def verified_identity(title, source):
    """Reuse locally verified publisher identity without network/model calls."""
    from .doi_context import title_match_score
    registry = Path(__file__).resolve().parents[2]/'config/verified_identities.json'
    if not registry.exists():
        return None
    entries=json.loads(registry.read_text(encoding='utf-8'))
    file_hash=hashlib.sha256(Path(source).read_bytes()).hexdigest() if source and Path(source).is_file() else ''
    exact=[e for e in entries if file_hash and file_hash==e.get('pdf_sha256')]
    if exact:
        return exact[0]
    hits=[e for e in entries if title_match_score(title,e['title'])>=.97]
    if len({e['doi'] for e in hits})==1:
        return hits[0]
    return None


def reference_only(chunk):
    sections = chunk.get('section_path', [])
    exact = any(re.fullmatch(r'(?:\d+[.\s]*)?(?:references|bibliography|supporting references)', str(s).strip(), re.I) for s in sections)
    text = chunk['text_clean']
    citations = len(re.findall(r'(?:\[\d+\]|\(\d+\))', text))
    years = len(re.findall(r'\b(?:19|20)\d{2}\b', text))
    return bool(exact and citations >= 2 and years >= 2)


def extraction_damage_reasons(chunk):
    """Return only high-confidence extraction failures, not valid LaTeX."""
    text = chunk.get('text_clean', '')
    reasons = []
    # Inspect suspicious formula placeholders before masking valid scientific spans.
    if len(re.findall(r'\\not\s*\{\s*q\s*\}', text)) >= 2:
        reasons.append('repeated_formula_placeholder')
    if '\ufffd' in text:
        reasons.append('unicode_replacement_character')
    if any(ord(char) < 32 and char not in '\n\r\t' for char in text):
        reasons.append('control_character')
    # Letter-spaced prose/axis labels are damage, but spacing inside a protected
    # formula such as $\\mathrm { C D 8 ^ { + } \\~ T }$ is valid TeX and is
    # rendered by the human-facing MathJax layer.
    from .text import protected_scientific_spans
    prose = text
    for start, end in reversed(protected_scientific_spans(text)):
        prose = prose[:start] + ' ' + prose[end:]
    if re.search(r'\b(?:[A-Za-z]\s+){5,}[A-Za-z]\b', prose):
        reasons.append('letter_by_letter_fragmentation')
    return reasons


def normalize_page_text(text):
    return re.sub(r'[^a-z0-9]', '', text.lower())


def improve_folder(folder, summary, chunks):
    folder = Path(folder)
    revision = 'ingest-quality-20260913-v6'
    if summary.get('ingest_quality', {}).get('revision') == revision:
        return summary, chunks
    removed = [x for x in chunks if reference_only(x)]
    kept = [x for x in chunks if not reference_only(x)]
    if not kept:
        kept, removed = chunks, []
    pages = []
    from .source_text_repair import content_pages, pdf_pages
    try:
        sidecar_pages = [normalize_page_text(p) for p in content_pages(folder)]
    except Exception:
        sidecar_pages = []
    pdf = Path(summary.get('source_pdf') or '')
    if any(x.get('page_start') is None for x in kept) and pdf.is_file():
        try:
            pages = [normalize_page_text(p) for p in pdf_pages(pdf)]
        except Exception:
            runtime=Path(__file__).resolve().parents[2]/'.mineru-venv/Scripts/python.exe'
            if runtime.exists():
                try:
                    code="import json,sys;from pypdf import PdfReader;r=PdfReader(sys.argv[1]);o=[]\nfor p in r.pages:\n try:o.append(p.extract_text() or '')\n except Exception:o.append('')\nprint(json.dumps(o))"
                    result=subprocess.run([str(runtime),'-c',code,str(pdf)],capture_output=True,timeout=90,check=True)
                    pages=[normalize_page_text(x) for x in json.loads(result.stdout)]
                except Exception:
                    pages=[]
    restored = 0
    for i, chunk in enumerate(kept):
        chunk['ordinal'] = i
        chunk['previous_chunk_id'] = kept[i-1]['chunk_id'] if i else None
        chunk['next_chunk_id'] = kept[i+1]['chunk_id'] if i+1 < len(kept) else None
        if chunk.get('page_start') is None and (pages or sidecar_pages):
            spans = chunk.get('sentence_spans', [])
            matched = []
            for span in spans:
                for text in (normalize_page_text(span.get('raw_text','')), normalize_page_text(span.get('clean_text',''))):
                    if len(text) < 50:
                        continue
                    found=False
                    for page_source,page_list in [('mineru_content_list',sidecar_pages),('native_pdf_text',pages)]:
                        hits = [j+1 for j,p in enumerate(page_list) if text in p]
                        if len(hits)==1:
                            span['page']=hits[0]
                            span['page_end']=hits[0]
                            span['page_evidence']=page_source+':exact_span'
                            matched.append(hits[0]); found=True
                            break
                        # Two long unique anchors establish bounds even when
                        # inline citation markers differ in the clean version.
                        if len(text)>=140:
                            starts=[(j+1,p.find(text[:70])) for j,p in enumerate(page_list) if text[:70] in p and p.count(text[:70])==1]
                            ends=[(j+1,p.find(text[-70:])) for j,p in enumerate(page_list) if text[-70:] in p and p.count(text[-70:])==1]
                            if len(starts)==len(ends)==1 and 0<=ends[0][0]-starts[0][0]<=1 and (starts[0][0]!=ends[0][0] or starts[0][1]<=ends[0][1]):
                                span['page']=starts[0][0]; span['page_end']=ends[0][0]
                                span['page_evidence']=page_source+':unique_70char_edge_anchors'
                                matched.extend([starts[0][0],ends[0][0]]); found=True
                                break
                    if found:
                        break
            # Only establish a range if both edge sentences were located.
            if spans and spans[0].get('page') and spans[-1].get('page') and matched:
                chunk['page_start'] = min([s['page'] for s in spans if s.get('page')]+matched)
                chunk['page_end'] = max([s.get('page_end') or s['page'] for s in spans if s.get('page')]+matched)
                restored += 1
    if any(c.get('page_start') is None for c in kept):
        from .page_recovery import recover_pages
        try:
            restored += recover_pages(folder, kept, pdf_pages(pdf) if pdf.is_file() else [], content_pages(folder))
        except (OSError, ValueError):
            pass
    damaged = []
    safe = []
    for chunk in kept:
        reasons = extraction_damage_reasons(chunk)
        if reasons:
            damaged.append({**chunk, 'exclusion_reasons': reasons})
        else:
            safe.append(chunk)
    if not safe and kept:
        raise RuntimeError(
            'All candidate chunks contain unresolved extraction damage; '
            'the document requires targeted OCR before indexing.'
        )
    kept = safe
    for i, chunk in enumerate(kept):
        chunk['ordinal'] = i
        chunk['previous_chunk_id'] = kept[i-1]['chunk_id'] if i else None
        chunk['next_chunk_id'] = kept[i+1]['chunk_id'] if i+1 < len(kept) else None
    (folder/'08_excluded_reference_chunks.json').write_text(json.dumps(removed,ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'08_excluded_extraction_damage_chunks.json').write_text(json.dumps(damaged,ensure_ascii=False,indent=2),encoding='utf-8')
    summary['chunk_count'] = len(kept)
    reason_counts = {}
    for chunk in damaged:
        for reason in chunk['exclusion_reasons']:
            reason_counts[reason] = reason_counts.get(reason, 0) + 1
    summary['ingest_quality'] = {
        'revision': revision,
        'reference_chunks_excluded': len(removed),
        'extraction_damage_chunks_quarantined': len(damaged),
        'extraction_damage_reasons': reason_counts,
        'page_ranges_restored': restored,
        'page_ranges_unresolved': sum(x.get('page_start') is None for x in kept),
    }
    # Make the incremental importer notice page/structure changes too.
    summary['chunk_schema_version'] = str(summary.get('chunk_schema_version','')).split('+quality')[0] + '+quality6'
    (folder/'06_chunks.json').write_text(json.dumps(kept,ensure_ascii=False,indent=2),encoding='utf-8')
    (folder/'00_summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2),encoding='utf-8')
    with (folder/'06_chunks.csv').open('w',encoding='utf-8-sig',newline='') as stream:
        writer=csv.DictWriter(stream,fieldnames=list(kept[0]))
        writer.writeheader()
        writer.writerows(kept)
    cards=''.join('<article id="'+html.escape(c['chunk_id'])+'"><h2>'+html.escape(c['chunk_id'])+'</h2><p>PDF页码：'+str(c.get('page_start'))+'—'+str(c.get('page_end'))+'</p><p>'+html.escape(' > '.join(c['section_path']))+'</p><p>'+html.escape(c['text_clean'])+'</p></article>' for c in kept)
    from .readable_science import readable_html
    display=readable_html('<!doctype html><html><head><meta charset="utf-8"><title>已核验切块</title><style>body{font:18px sans-serif;max-width:1100px;margin:40px auto;line-height:1.7}article{border-bottom:1px solid #ccc;padding:20px}h2{font-size:20px}</style></head><body><h1>'+html.escape(summary.get('title',''))+'</h1>'+cards+'</body></html>')
    display=display.replace('/static/science/',(Path(__file__).parent/'static').as_uri()+'/')
    (folder/'09_verified_chunks.html').write_text(display,encoding='utf-8')
    return summary, kept
