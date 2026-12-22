from contextlib import closing
import sqlite3
import pytest
from chiral_rag.spectra import catalog

@pytest.fixture()
def sample(tmp_path,monkeypatch):
    path=tmp_path/'test.sqlite'
    monkeypatch.setattr(catalog,'DATABASE',path)
    with closing(sqlite3.connect(':memory:')) as text,closing(catalog.create(path)) as db,db:
        text.executescript("""
        CREATE TABLE documents(document_id,doi,title,context_title,document_role);
        CREATE TABLE chunks(chunk_id,document_id,page_start,page_end,ordinal,text_clean);
        INSERT INTO documents VALUES ('d1','10.1000/ab','Gold particles',NULL,'main'),('d2','10.1000/cd','Silver',NULL,'supplementary');
        INSERT INTO chunks VALUES ('c1','d1',1,3,0,'shell synthesis'),('c2','d1',4,5,1,'control'),('c3','d2',2,3,0,'silver');
        """)
        for doc,name,unit in [('d1','CD','nm'),('d2','Raman','cm-1')]:
            cfg=dict(doc=doc,name=name,page=2,units=unit,box=[10,10,120,80])
            line=dict(color='#008080',points=[[599,None],[600,2],[601,-1]],coverage=.67,count=2)
            record=dict(config=cfg,series=[line],note='',engine='pixel')
            catalog.insert(db,text,doc,record)
            catalog.insert(db,text,doc,record)
    return path

def test_scope_and_page(sample):
    assert catalog.search('拉曼',[])[0]['id']=='d2'
    assert [r['id'] for r in catalog.search('谱图',[],'https://doi.org/10.1000/AB')]==['d1']
    assert catalog.search('圆二色',[])[0]['chunks']==['c1']
    assert not catalog.search('gold',[],'10.1000/missing')
    assert catalog.search('shell',[])[0]['doc']=='d1'
    assert catalog.search('unrelated',[dict(chunk_id='c3')])[0]['doc']=='d2'

def test_units_and_missing_values(sample):
    assert [r['doc'] for r in catalog.search('600 nm',[])]==['d1']
    assert [r['doc'] for r in catalog.search('600 cm⁻¹',[])]==['d2']
    assert len(catalog.index())==2
    assert catalog.read('d1')['series'][0]['points'][0][1] is None
    assert catalog.read('d1')['series'][0]['count']==2

def test_missing_catalog(tmp_path):
    assert catalog.search('CD',[],path=tmp_path/'absent')==[]

def test_numeric_sources(sample):
    import json,zlib
    from chiral_rag.spectra.numeric import collect
    from chiral_rag.generator import evidence_prompt
    data = [[500+i,20-abs(i-20)] for i in range(41)]
    with closing(sqlite3.connect(sample)) as db,db:
        db.execute("UPDATE plots SET engine='vector',units='Wavelength (nm) / CD (mdeg)' WHERE id='d1'")
        db.execute("UPDATE curves SET xy=? WHERE plot='d1'",(zlib.compress(json.dumps(data).encode()),))
    panel,items=collect('CD 515 nm 和 520 nm',[],'10.1000/ab')
    assert panel['spectra'][0]['readings']
    assert items[0]['plot_id']=='d1'
    assert '515.0 nm 时 y≈15' in evidence_prompt('CD',items)
    assert '520.0 nm 时 y≈20' in evidence_prompt('CD',items)
    assert not collect('CD 515 nm',[],'10.1000/cd')[1]
    assert not collect('CD 700 nm',[],'10.1000/ab')[1]
    assert not collect('拉曼峰位',[],'10.1000/ab')[1]
    assert not collect('合成时间',[{'chunk_id':'c1'}])[1]

def test_offsets_and_disagreement():
    from chiral_rag.spectra.numeric import trace
    line=dict(points=[[i,20-abs(i-20)] for i in range(41)],coverage=1,color='red',check=dict(shared=40,p95_px=9))
    assert not trace(line,1,'pixel',None,'nm',True)
    result=trace(line,1,'vector',None,'cm⁻¹',False)
    assert '20.0 cm⁻¹' in result and 'y≈' not in result
