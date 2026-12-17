"""Repair only characters/spacing that can be located uniquely in PDF text."""
import hashlib
import json
import re
import subprocess
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

def pdf_pages(source):
    path=Path(source or '')
    if not path.is_file():
        return []
    with path.open('rb') as stream:
        sha=hashlib.file_digest(stream,'sha256').hexdigest()
    cache=ROOT/'data/pdf_text_cache'/(sha+'.json')
    if cache.exists():
        return json.loads(cache.read_text(encoding='utf-8'))
    try:
        from pypdf import PdfReader
        pages=[]
        for page in PdfReader(path).pages:
            try:
                pages.append(page.extract_text() or '')
            except Exception:
                # One malformed embedded font must not make every other page
                # unreadable. MinerU sidecars/OCR remain available for the page.
                pages.append('')
    except ImportError:
        runtime=ROOT/'.mineru-venv/Scripts/python.exe'
        code='import json,sys;from pypdf import PdfReader;r=PdfReader(sys.argv[1]);o=[]\nfor p in r.pages:\n try:o.append(p.extract_text() or "")\n except Exception:o.append("")\nprint(json.dumps(o))'
        result=subprocess.run([str(runtime),'-c',code,str(path)],capture_output=True,timeout=120,check=True)
        pages=json.loads(result.stdout)
    cache.parent.mkdir(parents=True,exist_ok=True)
    cache.write_text(json.dumps(pages,ensure_ascii=False),encoding='utf-8')
    return pages

def keyed(text):
    excluded=set()
    for m in re.finditer(r'<[^>]+>|\\[A-Za-z]+',text):excluded.update(range(*m.span()))
    positions=[];chars=[]
    for i,c in enumerate(text):
        if i in excluded:continue
        for expanded in unicodedata.normalize('NFKC',c):
            if expanded.isascii() and expanded.isalnum():
                positions.append(i);chars.append(expanded.lower())
    return ''.join(chars),positions

def repair_from_pages(text,pages):
    from .text import protected_scientific_spans
    indexed=[(p,*keyed(p)) for p in pages]
    changes=[]
    def locate(needle):
        hits=[]
        for page,(original,key,positions) in enumerate(indexed,1):
            start=key.find(needle)
            while start>=0:
                hits.append((page,original,positions,start))
                if len(hits)>1:
                    return []
                start=key.find(needle,start+1)
        return hits
    for match in re.finditer('[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]+',text):
        a,b=match.span()
        left=keyed(text[max(0,a-90):a])[0][-24:]
        right=keyed(text[b:b+90])[0][:24]
        if len(left)<12 or len(right)<12:
            continue
        hits=[]
        for length in (24,18,12):
            lkey=left[-length:];rkey=right[:length]
            for page,(original,key,positions) in enumerate(indexed,1):
                for found in re.finditer(re.escape(lkey)+r'[a-z]{0,3}'+re.escape(rkey),key):
                    a1=positions[found.start()+len(lkey)-1]+1
                    b1=positions[found.end()-len(rkey)]
                    gap=original[a1:b1]
                    # Restore only an explicit unique short symbol/letter gap.
                    # Never infer numerical values or consume surrounding words.
                    if 0<len(gap.strip())<=8 and not re.search(r'[0-9\ufffd\x00-\x1f]',gap.strip()) and '\n' not in gap.strip():
                        hits.append((page, gap))
            if hits:break
        if len(hits)!=1:continue
        page,gap=hits[0]
        replacement=re.sub(r'\s+',' ',gap).strip()
        # The anchor gap also contains punctuation already present around the
        # missing glyph. Do not duplicate '(Y)' into '((Y))'.
        left_positions=keyed(text[max(0,a-90):a])[1]
        right_positions=keyed(text[b:b+90])[1]
        prefix=text[max(0,a-90)+left_positions[-1]+1:a].strip() if left_positions else ''
        suffix=text[b:b+right_positions[0]].strip() if right_positions else ''
        if prefix and replacement.startswith(prefix):replacement=replacement[len(prefix):].strip()
        if suffix and replacement.endswith(suffix):replacement=replacement[:-len(suffix)].strip()
        if not replacement or len(replacement)>max(3,len(match.group())):continue
        if len(replacement)>1 and not re.fullmatch(r'[A-Za-z]{1,3}|[−–—-]{1,2}',replacement):continue
        changes.append({'start':a,'end':b,'before':match.group(),'after':replacement,'pdf_page':page,'method':'unique_pdf_symbol_context'})
    protected=protected_scientific_spans(text)
    for match in re.finditer(r'\b[A-Za-z](?:\s+[A-Za-z]){11,}\b',text):
        a,b=match.span()
        if any(x<b and y>a for x,y in protected):
            continue
        hits=locate(keyed(match.group())[0])
        if not hits:
            continue
        page,original,positions,start=hits[0]
        length=len(keyed(match.group())[0])
        replacement=re.sub(r'\s+',' ',original[positions[start]:positions[start+length-1]+1])
        if re.search(r'\b(?:[A-Za-z]\s+){5,}[A-Za-z]\b',replacement) or not re.search('[A-Za-z]{4,}',replacement):
            continue
        changes.append({'start':a,'end':b,'before':match.group(),'after':replacement,'pdf_page':page,'method':'unique_pdf_letter_sequence'})
    changes.sort(key=lambda c:c['start'])
    for c in reversed(changes):
        text=text[:c['start']]+c['after']+text[c['end']:]
    return text,changes

def repair_source(text,source):
    verified = []
    if not re.search(r'[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]|\b[A-Za-z](?:\s+[A-Za-z]){11,}\b',text):
        return text,verified
    try:
        damaged=lambda value: bool(re.search(r'[\ufffd\x00-\x08\x0b\x0c\x0e-\x1f]|\b[A-Za-z](?:\s+[A-Za-z]){11,}\b',value))
        repaired,changes=repair_from_pages(text,pdf_pages(source))
        if damaged(repaired):
            evidence=font_pages(source)
            repaired,extra=repair_from_pages(repaired,evidence.get('pages',[]))
            for c in extra:c['method']='font_recovered_'+c['method']
            changes.extend(extra)
        if damaged(repaired):
            evidence=targeted_ocr_pages(source)
            repaired,extra=repair_from_pages(repaired,evidence)
            for c in extra:c['method']='targeted_ocr_'+c['method']
            changes.extend(extra)
        return repaired,verified + changes
    except Exception:
        return text,verified


def font_pages(source):
    try:
        from .pdf_font_recovery import corrected_pages
        return corrected_pages(source)
    except ImportError:
        runtime=ROOT/'.mineru-venv/Scripts/python.exe'
        code='import sys,json;sys.path.insert(0,sys.argv[1]);from chiral_rag.pdf_font_recovery import corrected_pages;print(json.dumps(corrected_pages(sys.argv[2])))'
        r=subprocess.run([str(runtime),'-c',code,str(ROOT/'src'),str(source)],capture_output=True,timeout=180,check=True)
        return json.loads(r.stdout)


def targeted_ocr_pages(source):
    """Load only hash-bound OCR pages created by the anomaly audit."""
    path=Path(source or '')
    if not path.is_file():
        return []
    with path.open('rb') as stream:
        sha=hashlib.file_digest(stream,'sha256').hexdigest()
    cache=ROOT/'data/targeted_ocr_cache'/(sha+'.json')
    if not cache.exists():
        return []
    payload=json.loads(cache.read_text(encoding='utf-8'))
    if payload.get('pdf_sha256')!=sha:
        return []
    indexed={int(page):text for page,text in payload.get('pages',{}).items() if str(page).isdigit()}
    if not indexed:
        return []
    pages=['']*max(indexed)
    for page,text in indexed.items():
        if page>0:
            pages[page-1]=str(text)
    return pages

def content_pages(folder):
    path=Path(folder)/'01_mineru_content_list.json'
    if not path.exists():
        return []
    data=json.loads(path.read_text(encoding='utf-8'))
    def strings(value):
        if isinstance(value,str):
            return value
        if isinstance(value,list):
            return ' '.join(strings(v) for v in value)
        if isinstance(value,dict):
            return ' '.join(strings(v) for k,v in value.items() if k not in {'bbox','type','path','level','img_path','page_idx'})
        return ''
    if isinstance(data,list) and data and isinstance(data[0],list):
        return [strings(p) for p in data]
    if isinstance(data,list) and any(isinstance(v,dict) and 'page_idx' in v for v in data):
        pages=['']*(max(int(v.get('page_idx',0)) for v in data)+1)
        for item in data:
            pages[int(item.get('page_idx',0))]+=' '+strings(item)
        return pages
    return []

