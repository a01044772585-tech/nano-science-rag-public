"""Run with the spectrum environment, passing two local supplementary PDFs."""
from pathlib import Path
import argparse,sys,csv
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]/'Scientific_PDF_Cleaner_v2.1.3_Source/src/chiral_rag/spectra'))
import auto,worker

def peak(s,raman):
    return max((y,x) for x,y in s['points'] if y is not None and (not raman or 980<=x<=1020))[1]

def measure(cd,raman):
    rows=[]
    for file,page,items in [(cd,25,[
        ('S25a',[103,107,280,243],[402,878,-178,217],'pixel'),
        ('S26a',[105,499,297,645],[400-1.02*400/158.58,400+190.98*400/158.58,-55.26*1500/117.78,90.74*1500/117.78],'vector')]),
        (raman,40,[('S33',[116,75,480,327],[1000-68.67*600/271.97,1000+295.33*600/271.97,-.78*2500/14.19,251.22*2500/14.19],'vector')])]:
        results=[]
        auto.emit=lambda **event:results.append(event['record']) if 'record' in event else None
        auto.scan(file,page)
        for name,box,axes,mode in items:
            # Reference settings are supplied ONLY to the manual branch, after the blind scan.
            reference=worker.run(dict(file=file,page=page,box=box,axes=axes,mode=mode,
                action='preview',colors=['#000000','#ff0000','#0000ff','#008000','#808000'],
                tol=65,masks=[[218,107,280,179],[103,205.75,178,238]]))
            matches=[a for a in results if max(abs(x-y) for x,y in zip(a['config']['box'],box))<6]
            assert len(matches)==1,(name,len(matches))
            series=matches[0]['series']
            assert len(series)==len(reference['series'])
            for s in reference['series']:
                t,=[z for z in series if z['color']==s['color']]
                x=peak(s,name=='S33');y=peak(t,name=='S33')
                rows.append([name,s['color'],round(x,4),round(y,4),round(y-x,4),s['count'],t['count'],len(t['points']),matches[0]['engine']])
    return rows

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('cd');p.add_argument('raman')
    a=p.parse_args()
    rows=measure(a.cd,a.raman)
    with (here/'peaks.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow('figure color reference automatic delta reference_points auto_points columns engine'.split());w.writerows(rows)
    for name in ('S25a','S26a','S33'):
        r=[i for i in rows if i[0]==name]
        print(name,len(r),sum(i[6] for i in r),sum(abs(i[4]) for i in r)/len(r),max(abs(i[4]) for i in r))
