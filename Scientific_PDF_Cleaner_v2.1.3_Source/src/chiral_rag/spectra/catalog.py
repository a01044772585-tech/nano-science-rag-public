"""Local spectrum catalog. Numerical candidates stay separate from textual evidence."""
import json
import re
import sqlite3
import zlib
from contextlib import closing
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
DATABASE = ROOT / 'data/retrieval/spectra.sqlite'
TEXT = DATABASE.with_name('scientific_rag.sqlite')
SCHEMA = """
CREATE TABLE IF NOT EXISTS sources(sha256 TEXT PRIMARY KEY,doc TEXT NOT NULL);
CREATE TABLE IF NOT EXISTS plots(
    id TEXT PRIMARY KEY, doc TEXT NOT NULL, doi TEXT, title TEXT, role TEXT,
    page INTEGER NOT NULL, engine TEXT, origin TEXT, label TEXT, units TEXT,
    config TEXT, note TEXT, traces INTEGER, points INTEGER);
CREATE INDEX IF NOT EXISTS plots_doc_page ON plots(doc,page);
CREATE INDEX IF NOT EXISTS plots_doi ON plots(doi);
CREATE TABLE IF NOT EXISTS curves(
    plot TEXT REFERENCES plots(id) ON DELETE CASCADE, seq INTEGER,
    color TEXT, valid INTEGER, coverage REAL, peak_x REAL, peak_y REAL, xy BLOB, audit TEXT,
    PRIMARY KEY(plot,seq));
CREATE TABLE IF NOT EXISTS links(
    plot TEXT REFERENCES plots(id) ON DELETE CASCADE, chunk TEXT, PRIMARY KEY(plot,chunk));
CREATE INDEX IF NOT EXISTS by_chunk ON links(chunk);
CREATE VIRTUAL TABLE IF NOT EXISTS spectra_fts USING fts5(label,title,context,tokenize='unicode61');
"""
ALIASES = {
    '圆二色':'cd', '圆二色性':'cd', '消光':'extinction', '拉曼':'raman', '表面增强拉曼':'raman',
    '吸收':'absorbance','波长':'wavelength','sers':'raman','衍射':'diffraction','手性':'chiral',
    '金纳米':'gold', '荧光':'fluorescence','红外':'ftir','光致发光':'photoluminescence',
}

def reader(path):
    con=sqlite3.connect(Path(path).resolve().as_uri()+'?mode=ro',uri=True,timeout=10)
    con.row_factory=sqlite3.Row
    return con

def create(path):
    path.parent.mkdir(parents=True,exist_ok=True)
    db=sqlite3.connect(path,timeout=20)
    db.execute('PRAGMA foreign_keys=ON')
    db.executescript(SCHEMA)
    return db

def insert(db,text,key,record):
    cfg=record['config']
    doc,page=cfg['doc'],int(cfg['page'])
    info=text.execute('SELECT doi,coalesce(nullif(context_title,\'\'),title),document_role FROM documents WHERE document_id=?',(doc,)).fetchone()
    if not info and re.fullmatch('local-[0-9a-f]{64}',doc):
        info=('',cfg.get('local_title','本地谱图'),'local')
    if not info:raise ValueError('谱图找不到对应论文')
    doi,title,role=info
    chunks=text.execute('''SELECT chunk_id,text_clean FROM chunks WHERE document_id=?
        AND page_start<=? AND coalesce(page_end,page_start)>=? ORDER BY ordinal''',(doc,page,page)).fetchall()
    origin='auto' if cfg['name'].startswith('自动 · ') else 'manual'
    curves=record['series']
    old=db.execute('SELECT rowid FROM plots WHERE id=?',(key,)).fetchone()
    if old:
        db.execute('DELETE FROM spectra_fts WHERE rowid=?',(old[0],))
        db.execute('DELETE FROM plots WHERE id=?',(key,))
    total=sum(s['count'] for s in curves)
    row=db.execute('INSERT INTO plots VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)',
        (key,doc,doi,title,role,page,record['engine'],origin,cfg['name'],cfg['units'],
         json.dumps(cfg,ensure_ascii=False,allow_nan=False),record['note'],len(curves),total))
    db.execute('INSERT INTO spectra_fts(rowid,label,title,context) VALUES(?,?,?,?)',
        (row.lastrowid,cfg['name']+' '+cfg['units'],title,' '.join(r[1] or '' for r in chunks)))
    db.executemany('INSERT INTO links VALUES(?,?)',[(key,r[0]) for r in chunks])
    for seq,s in enumerate(curves,1):
        valid=[(y,x) for x,y in s['points'] if y is not None]
        assert len(valid)==s['count']
        y,x=max(valid,default=(None,None))
        data=zlib.compress(json.dumps(s['points'],allow_nan=False,separators=(',',':')).encode(),6)
        db.execute('INSERT INTO curves VALUES(?,?,?,?,?,?,?,?,?)',
                   (key,seq,s['color'],len(valid),s['coverage'],x,y,data,json.dumps(s.get('check'))))

def add(key,record):
    if record['config']['doc'].startswith('local-'):
        from . import documents
        record['config']['local_title']=documents()[record['config']['doc']]['title']
    with closing(create(DATABASE)) as db, closing(reader(TEXT)) as text, db:
        insert(db,text,key,record)

def index():
    if not DATABASE.exists():return []
    with closing(reader(DATABASE)) as db:
        return [dict(id=r[0],config=json.loads(r[1]),engine=r[2],count=r[3])
                for r in db.execute('SELECT id,config,engine,traces FROM plots ORDER BY doc,page,id')]

def read(key):
    if not DATABASE.exists():return
    with closing(reader(DATABASE)) as db:
        row=db.execute('SELECT * FROM plots WHERE id=?',(key,)).fetchone()
        if not row:return
        lines=[dict(check=json.loads(s['audit']),color=s['color'],points=json.loads(zlib.decompress(s['xy'])),count=s['valid'],coverage=s['coverage'])
               for s in db.execute('SELECT * FROM curves WHERE plot=? ORDER BY seq',(key,))]
        return dict(id=key,engine=row['engine'],config=json.loads(row['config']),note=row['note'],series=lines)

def search(query,evidence,doi='',limit=8,path=None):
    path=path or DATABASE
    if not path.exists():return []
    low=query.lower()
    evidence=[item for item in evidence or () if isinstance(item,dict)]
    found=re.search(r'10\.\d{4,9}/[-a-z0-9._;/()]+',low)
    scope=(doi or (found.group().rstrip('.,)') if found else '')).strip().lower()
    scope=re.sub(r'^https?://(?:dx\.)?doi\.org/','',scope)
    if found:low=low.replace(found.group(),' ')
    words=re.findall(r'[a-z][a-z0-9]{1,35}',low)
    terms={w for w in words if w not in {'the','and','of','on','at','or','is','in','to','for','what','from','with','nm','cm','show','spectra','spectrum'}}
    if 'sers' in terms:terms.add('raman')
    terms.update(v for k,v in ALIASES.items() if (k in low if not k.isascii() else k in words))
    if 'circular dichroism' in low:terms.add('cd')
    kinds=terms & {'cd','raman','extinction','absorbance','diffraction','wavelength','ftir'}
    chunk_ids={str(e.get('chunk_id')) for e in evidence if e.get('chunk_id')}
    papers={str(e.get('doi')).lower():i for i,e in reversed(list(enumerate(evidence))) if e.get('doi')}
    numeric=re.search(r'(\d+(?:\.\d+)?)\s*(nm|纳米|cm[-⁻]?1|cm⁻¹)',low)
    generic=any(w in low for w in ('谱图','光谱','spectra','spectrum','曲线'))
    with closing(reader(path)) as db:
        hits={}
        if terms:
            expr=' OR '.join('"'+w+'"' for w in sorted(terms)[:24])
            hits=dict(db.execute('SELECT rowid,bm25(spectra_fts,12,4,1) FROM spectra_fts WHERE spectra_fts MATCH ?',(expr,)))
        linked=set()
        if chunk_ids:
            sql='SELECT DISTINCT plot FROM links WHERE chunk IN ('+','.join('?' for _ in chunk_ids)+')'
            linked={r[0] for r in db.execute(sql,tuple(chunk_ids))}
        peaks={}
        if numeric:
            target=float(numeric[1])
            peaks=dict(db.execute('SELECT plot,min(abs(peak_x-?)) FROM curves GROUP BY plot',(target,)))
        candidates=[]
        for r in db.execute('''SELECT rowid,id,doc,doi,title,role,page,engine,origin,label,units,traces,points
                                FROM plots WHERE ?='' OR lower(doi)=?''',(scope,scope)):
            key=r['id']
            rank=papers.get((r['doi'] or '').lower())
            match=r['rowid'] in hits
            exact=key in linked
            label=(r['label']+' '+r['units']).lower()
            kind=any(re.search(r'\b'+k+r'\b',label) for k in kinds)
            dist=peaks.get(key)
            near=dist is not None and dist<=5 and (('nm' in label)==(numeric[2] in ('nm','纳米'))) and ('nm' in label or 'cm' in label)
            if not (scope or (generic and not terms and not numeric) or match or exact or rank is not None or near or kind):continue
            if kinds and not (kind or exact or match or near or scope):continue
            score=35*kind+18*near+13*exact+(9/(1+rank) if rank is not None else 0)+min(12,-hits.get(r['rowid'],0))
            item=dict(r)
            item.pop('rowid')
            item['reason']='谱种匹配' if kind else '切片页关联' if exact else '同篇论文' if rank is not None or scope else '词项匹配' if match else '谱图库'
            if near:
                item['reason']+=' · 最高点横坐标相差 ≤ 5 '+('nm' if numeric[2] in ('nm','纳米') else 'cm⁻¹')
            candidates.append((-score,r['origin']!='manual',key,item))
        output=[]
        groups=[]
        for *_,item in sorted(candidates):
            if len(output)>=limit:break
            box=json.loads(db.execute("SELECT config FROM plots WHERE id=?",(item['id'],)).fetchone()[0])['box']
            if any(item['doc']==doc and item['page']==page and max(abs(a-b) for a,b in zip(box,prior))<5 for doc,page,prior in groups):continue
            groups.append((item['doc'],item['page'],box))
            item['chunks']=[r[0] for r in db.execute('SELECT chunk FROM links WHERE plot=?',(item['id'],))]
            output.append(item)
        return output

def related(query,evidence,doi=''):
    if not DATABASE.is_file():return {}
    try:
        return {'spectra':search(query,evidence,doi)}
    except (sqlite3.Error,OSError):
        return {'spectra':[],'spectra_error':'谱图库读取失败，请检查分卷或重新恢复谱图库。'}

def statistics():
    if not DATABASE.exists():
        return {}
    try:
        with closing(reader(DATABASE)) as db:
            row=db.execute("""SELECT count(*) AS plots,count(DISTINCT doc) AS documents,
                            coalesce(sum(traces),0) AS curves,coalesce(sum(points),0) AS points
                            FROM plots""").fetchone()
            return dict(row)
    except sqlite3.Error:
        return {}
