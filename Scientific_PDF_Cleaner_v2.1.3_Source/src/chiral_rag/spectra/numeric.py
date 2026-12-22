"""Numerical evidence derived from calibrated plot coordinates."""
import math
import re
import zlib
from . import catalog

KINDS = [
    (r'拉曼|raman|sers', r'raman|sers'),
    (r'圆二色|circular dichroism|(?<![a-z])cd(?![a-z])|mdeg',r'\bcd\b|mdeg'),
    (r'消光|extinction',r'extinction'),
    (r'吸收|absorb',r'absorb'),
    (r'不对称因子|不对称度|dissymmetry|各向异性因子|g[- ]?factor|g值',r'g[- ]?factor'),
    (r'荧光|发光|photoluminescence',r'fluorescence|photoluminescence'),
    (r'xrd|衍射',r'xrd|diffraction'),
    (r'红外|ftir',r'ftir|infrared'),
]

def trace(line, seq, engine, target, unit, quantitative):
    if engine != 'vector':
        audit = line.get('check') or {}
        if ((line.get('coverage') or 0) < .8 or (audit.get('shared') or 0) < 30
                or audit.get('p95_px') is None or audit['p95_px'] > 3):
            return
    points = [(x,y) for x,y in line['points'] if y is not None and math.isfinite(x) and math.isfinite(y)]
    if len(points) < 30:
        return
    lo,hi = min(points),max(points)
    bottom,top = min(points,key=lambda p:p[1]),max(points,key=lambda p:p[1])
    if hi[0]<=lo[0] or top[1]<=bottom[1]:
        return
    def fmt(p):
        return f'{p[0]:.1f} {unit}' + (f' 时 y≈{p[1]:.3g}' if quantitative else '')
    values = []
    if target is not None:
        matched = False
        for requested in dict.fromkeys(target):
            p = min(points,key=lambda p:abs(p[0]-requested))
            if not lo[0]<=requested<=hi[0] or abs(p[0]-requested)>max(1.,(hi[0]-lo[0])*.003):
                continue
            matched = True
            if quantitative:
                values.append('邻近采样 '+fmt(p))
        if not matched:
            return
    for name,p in [('最高点',top),('最低点',bottom)]:
        if lo[0]<p[0]<hi[0] and (quantitative or p==top):
            values.append(name+' '+fmt(p))
    if values:
        return f"线{seq} {line['color']} "+'，'.join(values)

def collect(question, evidence, doi=''):
    """Return display candidates and separately citable numerical sources."""
    kinds = [v for k,v in KINDS if re.search(k,question,re.I)]
    page = re.search(r'(?:第\s*(?=\d+\s*页)|page\s*|p\.\s*)(\d+)',question,re.I)
    targets = re.findall(r'(\d+(?:\.\d+)?)\s*(nm|纳米|cm(?:\^?-1|⁻¹))',question,re.I)
    explicit = kinds or targets or re.search(r'峰位|光谱|谱图|曲线|波长|谱峰|spectr|wavelength|图中',question,re.I)
    scoped = doi or re.search(r'10\.\d{4,9}/',question)
    papers = {str(e.get('doi') or '').lower() for e in evidence if e.get('doi')}
    chunks = {e.get('chunk_id') for e in evidence}
    if not catalog.DATABASE.is_file():
        return {}, []
    try:
        hits = catalog.search(question,evidence,doi,limit=200 if explicit else 8)
    except (OSError,catalog.sqlite3.Error,ValueError):
        return {'spectra_error':'谱图库读取失败，已保留文本检索。'}, []
    def linked(h):
        return bool(chunks.intersection(h['chunks']))
    hits.sort(key=lambda h:(not linked(h),str(h['doi']).lower() not in papers))
    sources, selected = [], []
    for h in hits:
        axes = h['units']
        if page and int(page[1])!=h['page']:continue
        if kinds and not any(re.search(k,axes,re.I) for k in kinds):continue
        if not explicit and not linked(h):continue
        if not (scoped or linked(h) or str(h['doi']).lower() in papers or (kinds and not papers)):continue
        if not explicit and not re.search('手性|光学|响应|强度|偏振|共振|信号|峰|chiral|optical',question,re.I):continue
        x,y = (axes.split(' / ',1)+[''])[:2]
        unit = 'nm' if 'nm' in x.lower() else 'cm⁻¹' if 'cm' in x.lower() else ''
        if not unit:continue
        target = [float(n) for n,u in targets if u.lower().startswith('cm')==(unit=='cm⁻¹')] or None
        if targets and target is None:continue
        quantitative = bool(y and not re.search('未知|相对高度|像素|offset|pixel',y,re.I))
        try:
            record = catalog.read(h['id'])
            if not record:continue
            lines = [v for i,line in enumerate(record['series'],1)
                     if (v:=trace(line,i,h['engine'],target,unit,quantitative))]
        except (ValueError,TypeError,KeyError,OSError,catalog.sqlite3.Error,zlib.error):
            continue
        if not lines:continue
        note = '图中估读，极值仅限提取区间，颜色不代表样品身份。'
        if not quantitative:note+='纵轴未定标或含偏移，仅报告横坐标。'
        note+=f'共{len(record["series"])}条，列出{len(lines)}条可用曲线。'
        h['readings']=lines
        h['caution']=note
        selected.append(h)
        sources.append(dict(chunk_id='plot-'+h['id'],plot_id=h['id'],document_id=h['doc'],
            doi=h['doi'],title=h['title'],context_title=h['title'],document_role=h['role'],
            section_path=['谱图数值',axes],page_start=h['page'],page_end=h['page'],
            evidence_role='spectrum_estimate',retrieval_lanes=['spectra'],
            text_clean=f"【{axes}，{h['engine']}，PDF 第{h['page']}页】"+note+'；'.join(lines)))
        if len(sources)>=3:break
    return {'spectra':(selected+[h for h in hits if h not in selected])[:8]},sources
