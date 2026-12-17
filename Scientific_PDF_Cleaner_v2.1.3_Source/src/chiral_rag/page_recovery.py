"""Page provenance from exact text/parent units, never guessed from ordinals."""
import re
import json
import unicodedata
from pathlib import Path

def page_key(text):
    text=unicodedata.normalize('NFKC',text)
    text=re.sub(r'<[^>]+>', '', text)
    text=re.sub(r'\\(?:mathrm|mathsf|mathbf|mathit|textrm|text|sf|bf|rm)\b', '', text)
    return re.sub(r'[^a-z0-9]','',text.lower())

def locate_text(text, page_sets, minimum=18):
    key=page_key(text)
    if len(key)<minimum:return None
    for method,pages in page_sets:
        hits=[i+1 for i,p in enumerate(pages) if key in p]
        if len(hits)==1:return hits[0],hits[0],method+':exact'
        if len(key)>=100:
            first=[(i+1,p.find(key[:50])) for i,p in enumerate(pages) if p.count(key[:50])==1]
            last=[(i+1,p.find(key[-50:])) for i,p in enumerate(pages) if p.count(key[-50:])==1]
            if len(first)==len(last)==1 and 0<=last[0][0]-first[0][0]<=3 and (first[0][0]!=last[0][0] or first[0][1]<=last[0][1]):
                return first[0][0],last[0][0],method+':unique_edge_anchors'
    return None

def recover_pages(folder,chunks,pdf_texts,sidecar_texts):
    page_sets=[('mineru_unit',list(map(page_key,sidecar_texts))),('pdf_native',list(map(page_key,pdf_texts)))]
    path=Path(folder)/'02_clean.json'
    units={u['order']:u for u in json.loads(path.read_text(encoding='utf-8')).get('units',[])} if path.exists() else {}
    unit_locations={}
    exact_blocks={}
    content_path=Path(folder)/'01_mineru_content_list.json'
    def block_key(value):return re.sub(r'\s+',' ',value).strip()
    def collect(value,page):
        if isinstance(value,str):text=value
        elif isinstance(value,list):text=' '.join(collect(x,page) for x in value)
        elif isinstance(value,dict):text=' '.join(collect(v,page) for k,v in value.items() if k not in {'type','bbox','path','level','img_path','page_idx'})
        else:return ''
        key=block_key(text)
        if key:exact_blocks.setdefault(key,set()).add(page)
        for tag in re.findall(r'\\tag\s*\{(\d+)\}',text):exact_blocks.setdefault('('+tag+')',set()).add(page)
        return text
    if content_path.exists():
        data=json.loads(content_path.read_text(encoding='utf-8'))
        if isinstance(data,list):
            for i,value in enumerate(data):collect(value,i+1 if isinstance(value,list) else int(value.get('page_idx',0))+1)
    spans_by_unit={}
    for c in chunks:
        for s in c.get('sentence_spans',[]):spans_by_unit.setdefault(s.get('unit_order'),[]).append(s)
    for order,unit in units.items():
        raw=unit.get('raw_text','')
        exact=exact_blocks.get(block_key(raw),set())
        found=((next(iter(exact)),next(iter(exact)),'mineru_exact_block') if len(exact)==1 else None) or locate_text(raw,page_sets) or locate_text(unit.get('clean_text',''),page_sets)
        if found:unit_locations[order]=found
    # Repeated reagent paragraphs are disambiguated by independently located
    # neighboring units AND exact occurrence on the selected page.
    ordered=sorted(units)
    for _ in range(2):
        for index,order in enumerate(ordered):
            if order in unit_locations:continue
            unit=units[order];key=page_key(unit.get('raw_text',''))
            if len(key)<3:continue
            before=next((unit_locations[o] for o in reversed(ordered[:index]) if o in unit_locations),None)
            after=next((unit_locations[o] for o in ordered[index+1:] if o in unit_locations),None)
            if not before or not after or not 0<=after[0]-before[1]<=1:continue
            for method,pages in page_sets:
                hits=[p for p in range(before[1],after[0]+1) if p<=len(pages) and key in pages[p-1]]
                if len(hits)==1:
                    unit_locations[order]=(hits[0],hits[0],method+':exact_between_anchored_units');break
    restored=0
    for c in chunks:
        if c.get('page_start') is not None:continue
        spans=c.get('sentence_spans',[])
        for s in spans:
            if s.get('page') is not None:continue
            found=locate_text(s.get('raw_text',''),page_sets) or locate_text(s.get('clean_text',''),page_sets)
            parent=unit_locations.get(s.get('unit_order'))
            if not found and parent and parent[0]==parent[1]:
                # A short chemical abbreviation inherits an exactly located
                # single-page source unit, not merely the preceding chunk.
                found=(parent[0],parent[1],parent[2]+':parent_unit')
            if found:
                s.update(page=found[0],page_end=found[1],page_evidence=found[2])
        if spans and all(s.get('page') is not None for s in (spans[0],spans[-1])):
            c['page_start']=min(s['page'] for s in spans if s.get('page'))
            c['page_end']=max(s.get('page_end') or s['page'] for s in spans if s.get('page'))
            restored+=1
    return restored
