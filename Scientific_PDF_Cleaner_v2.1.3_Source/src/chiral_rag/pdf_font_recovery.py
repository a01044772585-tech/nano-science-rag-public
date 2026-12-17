"""Decode broken PDF font maps in memory; never rewrite the source PDF.

Only named glyphs or identical outlines in the installed Cambria font qualify.
No semantic model, OCR, or numerical inference participates in this operation.
"""
import re, io, json, hashlib, unicodedata
from pathlib import Path
from functools import lru_cache

ROOT=Path(__file__).resolve().parents[2]

def glyph_unicode(font,name):
    from fontTools.agl import toUnicode
    bare=name.lstrip('/')
    # These two STIX private glyphs were checked against rendered ACS pages:
    # E0D5 is a text dash; E0C8 is the double chemical bond.
    if 'STIXNonUnicode' in font:
        return {'uniE0D5':'—','uniE0C8':'='}.get(bare,'')
    aliases={'Delta1':'Δ','Theta1':'Θ','integraldisplay':'∫','parenleftBig':'(', 'parenrightBig':')', 'parenleftbig':'(', 'parenrightbig':')'}
    result=aliases.get(bare) or toUnicode(bare)
    if result and all(unicodedata.category(x) not in {'Cc','Co','Cn'} and x!='�' for x in result):return result
    return ''

def outline(font,name):
    try:
        coords,ends,flags=font['glyf'][name].getCoordinates(font['glyf'])
        if not coords:return None
        # Exact font-unit geometry, including contour endpoints and on-curve flags.
        return hashlib.sha256(repr((font['head'].unitsPerEm,list(coords),list(ends),[x&1 for x in flags])).encode()).hexdigest()
    except (KeyError,AttributeError):return None

@lru_cache(maxsize=1)
def cambria_outlines():
    from fontTools.ttLib import TTCollection
    path=Path('C:/Windows/Fonts/cambria.ttc')
    if not path.exists():return {}
    collection=TTCollection(path);out={}
    for font in collection.fonts:
        for cp,name in (font.getBestCmap() or {}).items():
            character=chr(cp)
            if unicodedata.category(character) in {'Cc','Co','Cn'}:continue
            key=outline(font,name)
            if key:out.setdefault(key,set()).add(unicodedata.normalize('NFKC',character))
    collection.close()
    return {k:next(iter(v)) for k,v in out.items() if len(v)==1}

def font_candidates(f):
    result={};font=str(f.get('/BaseFont',''));enc=f.get('/Encoding',{})
    if hasattr(enc,'get'):
        code=0
        for item in enc.get('/Differences',[]):
            if isinstance(item,int):code=item
            else:
                value=glyph_unicode(font,str(item))
                if value:result[code]=(value,'PDF glyph name '+str(item))
                code+=1
    # Some older SI PDFs contain no Unicode for their subset Cambria symbols.
    # Match only identical outlines to locally installed Cambria, not glyph IDs.
    desc=f.get('/FontDescriptor',{})
    if 'Cambria' in font and '/FontFile2' in desc and f.get('/Subtype')=='/TrueType':
        from fontTools.ttLib import TTFont
        embedded=TTFont(io.BytesIO(desc['/FontFile2'].get_data()))
        candidates={}
        for table in embedded['cmap'].tables:
            if table.platformID==3 and table.platEncID==0:
                for cp,name in table.cmap.items():
                    if 0xF000<=cp<=0xF0FF:candidates[cp-0xF000]=name
        outlines=cambria_outlines()
        for cp,name in candidates.items():
            key=outline(embedded,name)
            if key in outlines:result[cp]=(outlines[key],'exact embedded/installed Cambria outline')
        embedded.close()
    return result

def corrected_pages(source):
    from pypdf import PdfReader
    from pypdf.generic import DecodedStreamObject,NameObject
    from pypdf._cmap import get_encoding
    source=Path(source);sha=hashlib.sha256(source.read_bytes()).hexdigest()
    cache=ROOT/'data/pdf_text_cache'/(sha+'.font-v2.json')
    if cache.exists():return json.loads(cache.read_text(encoding='utf-8'))
    reader=PdfReader(source);seen=set();repairs=[]
    for page_no,page in enumerate(reader.pages,1):
        resources=page.get('/Resources',{})
        for ref in resources.get('/Font',{}).values():
            f=ref.get_object();identity=id(f)
            if identity in seen:continue
            seen.add(identity)
            if f.get('/Subtype') not in {'/Type1','/TrueType'}:continue
            candidates=font_candidates(f)
            if not candidates:continue
            try:
                encoding,mapping=get_encoding(f)
            except Exception:continue
            changed={}
            for code,(value,evidence) in candidates.items():
                decoded=encoding.get(code,chr(code)) if isinstance(encoding,dict) else chr(code)
                current=mapping.get(decoded,decoded)
                if current.startswith('/') or any(x=='�' or unicodedata.category(x) in {'Cc','Co','Cn'} for x in current):
                    changed[code]=value
                    repairs.append({'font':str(f.get('/BaseFont')),'code':code,'before':current,'after':value,'page_first_seen':page_no,'method':evidence})
            if not changed:continue
            # Keep all existing mappings and append repaired codes at the end.
            old=f['/ToUnicode'].get_data().decode('latin1') if '/ToUnicode' in f else '/CIDInit /ProcSet findresource begin 12 dict begin begincmap /CMapType 2 def 1 begincodespacerange <00> <FF> endcodespacerange endcmap end end'
            block='\n'+str(len(changed))+' beginbfchar\n'+''.join('<%02X> <%s>\n'%(cp,value.encode('utf-16-be').hex()) for cp,value in changed.items())+'endbfchar\n'
            stream=DecodedStreamObject();stream.set_data(old.replace('endcmap',block+'endcmap').encode('latin1'));f[NameObject('/ToUnicode')]=stream
    pages=[p.extract_text() or '' for p in reader.pages]
    output={'pages':pages,'font_repairs':repairs,'source_sha256':sha}
    cache.parent.mkdir(parents=True,exist_ok=True);cache.write_text(json.dumps(output,ensure_ascii=False),encoding='utf-8')
    return output
