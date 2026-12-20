"""Build a separate catalog from local spectrum records. No PDFs or scan logs are copied."""
import argparse, json, re, sys, sqlite3
from pathlib import Path
from contextlib import closing
sys.path.insert(0,str(Path(__file__).resolve().parent/'src'))
from chiral_rag.spectra import catalog,load_record

def build(source,text,target):
    if target.exists():raise FileExistsError('Choose a new output file')
    with closing(catalog.reader(text)) as corpus, closing(catalog.create(target)) as db, db:
        for f in sorted(source.glob('*.json')):
            if not re.fullmatch('[a-f0-9]{24}',f.stem):continue
            record=load_record(f)
            if record['config']['doc'].startswith('local-'):continue
            config=record['config']
            record['config']={k:config[k] for k in ('doc','page','name','units','axes','colors','tol','masks','mode','box')}
            if re.search(r'(?i)([a-z]:[\\/]|/users/|/home/|\.pdf\b|sk-[a-z0-9_-]{16,}|gh[pousr]_|github_pat_|@|https?://)',json.dumps([record['config'],record['note']],ensure_ascii=False)):
                raise ValueError('Sensitive metadata in '+f.stem)
            catalog.insert(db,corpus,f.stem,record)
        assert not db.execute('pragma foreign_key_check').fetchall()
        print('plots, papers, curves, points',db.execute('select count(*), count(distinct doc), sum(traces),sum(points) from plots').fetchone())
        print('by engine',db.execute('select engine,count(*) from plots group by engine').fetchall())
        print('plots with page links',db.execute('select count(distinct plot) from links').fetchone())
        assert db.execute('pragma integrity_check').fetchone()==('ok',)
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source',type=Path)
    parser.add_argument('text',type=Path)
    parser.add_argument('target',type=Path)
    args=parser.parse_args()
    build(args.source,args.text,args.target)
