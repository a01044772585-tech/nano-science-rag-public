"""Local, unreviewed spectra, separate from the verified evidence store."""
import json, hashlib, sqlite3, subprocess, threading, re
from pathlib import Path
from contextlib import closing
from . import catalog
import sys
from functools import lru_cache
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
STORE=ROOT/'data/spectra'
LOCK=threading.Lock()

def runtime():
    embedded=ROOT.parent/'runtime/python.exe'
    if embedded.is_file() and (ROOT/'.spectra-libs/rapidocr_onnxruntime').is_dir() and Path(sys.executable).resolve()==embedded.resolve():
        return embedded
    for env in ('.spectra-venv','.mineru-venv'):
        for path in ('Scripts/python.exe','bin/python'):
            exe=ROOT/env/path
            if exe.exists():return exe
    raise ValueError('请先按光谱工作台说明安装本地谱图环境')

@lru_cache(maxsize=1024)
def pdf_digest(file,mtime,size):
    with file.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def documents():
    with closing(sqlite3.connect((ROOT/'data/retrieval/scientific_rag.sqlite').as_uri()+'?mode=ro',uri=True)) as db:
        docs={str(i):dict(title=t,doi=d,role=k,file=str(ROOT/f) if f else '') for i,t,d,k,f in db.execute('select document_id,title,doi,document_role,source_pdf from documents')}

    folder=ROOT/'data/spectrum-pdfs'
    if folder.is_dir():
        known={}
        if catalog.DATABASE.exists():
            with closing(catalog.reader(catalog.DATABASE)) as db:
                if db.execute("SELECT 1 FROM sqlite_master WHERE name='sources'").fetchone():
                    known=dict(db.execute('SELECT sha256,doc FROM sources'))
        for f in folder.glob('*.pdf'):
            if f.is_symlink() or not f.is_file():continue
            stat=f.stat()
            digest=pdf_digest(f,stat.st_mtime_ns,stat.st_size)
            key=known.get(digest)
            if key in docs:
                docs[key]['file']=str(f)
            else:
                docs['local-'+digest]=dict(title=f.stem,doi='',role='local',file=str(f))
    return docs

def load_record(f):
    a=json.loads(f.read_text('utf8'))
    cfg=a['config']
    if cfg['name'].startswith('自动 · ') and ' / ' in cfg['units']:
        # Only show recognized titles. Preserve raw OCR for troubleshooting.
        x,y=cfg['units'].split(' / ',1)
        a['ocr']=cfg['units']
        mx=re.search(r'Raman(?: Shift)?(?: *\(cm.?1\))?|Wavelength(?: *\(nm\))?|Wavenumber(?: *\(cm.?1\))?|Binding Energy(?: *\(eV\))?|Energy(?: *\(eV\))?|Frequency|Diffraction|2θ|cm.?1|ppm|\bnm\b',x,re.I)
        my=re.search(r'相对高度.*|\bCD\b(?: *\(mdeg\))?|Extinction|Absorbance|Intensity|Transmission|mdeg|g.factor|Ellipticity',y,re.I)
        x=mx[0] if mx else '横轴单位未知'
        y=my[0] if my else '纵轴单位未知'
        cfg['units']=x+' / '+y
        cfg['name']='自动 · '+y+' '+x+' · '+cfg['name'].split(' · ')[-1]
        a['note']='自动估读，未核验样品归属及完整性。'+cfg['units']+'。'
    return a

@lru_cache(maxsize=8192)
def summary(f,mtime):
    a=load_record(f)
    return dict(id=f.stem,config=a['config'],engine=a['engine'],count=len(a['series']))

def api(q):
    action=q['action']
    if action=='status':return status()
    if action=='stop':
        STOP.set()
        return status()
    if action=='scan':
        docs=documents()
        if q.get('all') is True:
            ids=[i for i,d in docs.items() if Path(d['file'] or '').is_file()]
            if not ids:raise ValueError('公开语料不含 PDF，请先导入本机原文')
            return enqueue(ids)
        if q.get('doc') not in docs:raise ValueError('请先选择论文')
        return enqueue([q['doc']])
    if action=='index':
        docs=documents()
        for doc in docs.values():
            doc['available']=Path(doc.pop('file') or '').is_file()
        records=catalog.index()
        known={r['id'] for r in records}
        for f in STORE.glob('*.json'):
            if f.stem not in known:
                records.append(summary(f,f.stat().st_mtime_ns))
        records.sort(key=lambda r:(r['config']['doc'],r['config']['page']))
        try:extraction=runtime().is_file()
        except ValueError:extraction=False
        return dict(docs=docs,records=records,extraction=extraction)
    if action=='read':
        if not re.fullmatch('[a-f0-9]{24}',q['id']):raise ValueError('无效记录')
        a=catalog.read(q['id']) or load_record(STORE/(q['id']+'.json'))
        cfg=a['config']
        with closing(catalog.reader(catalog.TEXT)) as db:
            a['related']=[dict(r) for r in db.execute('''SELECT chunk_id,page_start,page_end,text_clean FROM chunks
                WHERE document_id=? AND page_start<=? AND coalesce(page_end,page_start)>=? ORDER BY ordinal LIMIT 8''',
                (cfg['doc'],cfg['page'],cfg['page']))]
        return a
    if action not in ('page','preview','save'):raise ValueError('不支持的操作')
    cfg={k:q[k] for k in ('doc','page','mode','name','units','box','axes','colors','tol','masks') if k in q}
    f=Path(documents()[cfg['doc']]['file'] or '')
    if not f.is_file() or f.suffix.lower()!='.pdf':raise ValueError('本机未找到该 PDF')
    exe=runtime()
    if not exe.exists():raise ValueError('请先安装 MinerU 环境')
    with LOCK:
        p=subprocess.run([str(exe),'-B','-X','utf8',str(HERE/'worker.py')],input=json.dumps(dict(cfg,file=str(f),action=action)),capture_output=True,encoding='utf8',timeout=75)
        if p.returncode:raise ValueError('谱图环境加载失败，请检查 MinerU 和谱图依赖')
        a=json.loads(p.stdout)
        if 'error' in a:raise ValueError(a['error'])
        if action=='page':return a
        a['config']=cfg
        if action=='save':
            if not cfg.get('name','').strip():raise ValueError('请填写图号与谱种')
            key=hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()[:24]
            STORE.mkdir(parents=True,exist_ok=True)
            tmp=STORE/(key+'.tmp')
            tmp.write_text(json.dumps(a,ensure_ascii=False),encoding='utf8')
            tmp.replace(STORE/(key+'.json'))
            catalog.add(key,a)
            a['id']=key
        return a

"""Serial background queue for automatic, unverified spectrum records."""
from collections import deque, Counter

QUEUE=deque()
MUTEX=threading.Lock()
STATE=dict(running=False,done=0,failed=0,found=0,page=0,total=0,doc='',message='就绪',errors={})
STOP=threading.Event()

def status():
    with MUTEX:
        return dict(STATE,queued=len(QUEUE))

def enqueue(ids):
    with MUTEX:
        if not STATE['running']:
            STOP.clear()
            STATE.update(running=True,lastError='',done=0,failed=0,found=0,page=0,total=0,doc='',message='准备扫描',errors={})
            QUEUE.extend(ids)
            threading.Thread(target=consume,daemon=True).start()
        else:
            known=set(QUEUE)|{STATE['doc']}
            QUEUE.extend(i for i in ids if i not in known)
    return status()

def imported(path):
    ids=[k for k,d in documents().items() if d['file'] and Path(d['file']).resolve()==path.resolve()]
    if ids:enqueue(ids)

def consume():
    while True:
        with MUTEX:
            if STOP.is_set() or not QUEUE:
                QUEUE.clear()
                STATE.update(running=False,message='已停止' if STOP.is_set() else '扫描结束')
                return
            doc=QUEUE.popleft()
            STATE.update(doc=doc,page=0,total=0,message='扫描中')
        try:
            f=Path(documents()[doc]['file'] or '')
            if not f.is_file() or f.suffix.lower()!='.pdf':raise ValueError('PDF 不存在')
            process_doc(doc,f)
            if not STOP.is_set():STATE['done']+=1
        except Exception as exc:
            STATE.update(failed=STATE['failed']+1,lastError=str(exc)[:160])

def process_doc(doc,f):
    STORE.mkdir(exist_ok=True,parents=True)
    logs=STORE/'logs'
    logs.mkdir(exist_ok=True)
    log=logs/(hashlib.sha256(doc.encode()).hexdigest()+'.json')
    fingerprint=[f.stat().st_size,f.stat().st_mtime_ns,3]
    if log.exists():
        old=json.loads(log.read_text('utf8'))
        if old['source']==fingerprint and all((STORE/(k+'.json')).exists() for k in old['records']):
            known={r['id'] for r in catalog.index()}
            for key in old['records']:
                if key not in known:
                    catalog.add(key,load_record(STORE/(key+'.json')))
            STATE['found']+=len(old['records'])
            return
    exe=runtime()
    keys=[]
    pages=[]
    with subprocess.Popen([str(exe),'-B','-X','utf8',str(HERE/'auto.py'),str(f)],
                          stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,encoding='utf8') as p:
        timer=threading.Timer(900,lambda:p.kill() if p.poll() is None else None)
        timer.daemon=True
        timer.start()
        try:
            for line in p.stdout:
                if STOP.is_set():return
                msg=json.loads(line)
                if 'page' in msg:
                    pages.append(msg)
                    errors=Counter(STATE['errors'])
                    errors.update(msg['errors'])
                    STATE.update(page=msg['page'],total=msg['total'],errors=dict(errors.most_common(12)))
                else:
                    a=msg['record']
                    a['config']['doc']=doc
                    key=hashlib.sha256(json.dumps(a,sort_keys=True).encode()).hexdigest()[:24]
                    tmp=STORE/(key+'.part')
                    tmp.write_text(json.dumps(a,ensure_ascii=False),encoding='utf8')
                    tmp.replace(STORE/(key+'.json'))
                    catalog.add(key,a)
                    keys.append(key)
                    STATE['found']+=1
            if p.wait() or not pages or len(pages)!=pages[-1]['total']:
                raise RuntimeError('扫描进程未完成，请检查 OCR 依赖或 PDF 文件')
        finally:
            timer.cancel()
            if p.poll() is None:p.kill()
    temp=log.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(doc=doc,source=fingerprint,records=keys,pages=pages),ensure_ascii=False),encoding='utf8')
    temp.replace(log)
