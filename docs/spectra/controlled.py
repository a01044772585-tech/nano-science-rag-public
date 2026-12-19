"""Create controlled raster-only PDF test pages or score them with the production pipeline."""
import csv,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
colors=['#2344b4','#ce3528','#008157','#a02499','#dc8400','#039aba']
x=np.linspace(400,800,801)
def signals(n):
    for i in range(n):
        u=530+14*i
        yield u, (120+8*i)*np.exp(-.5*((x-u)/19)**2)-90*np.exp(-.5*((x-u-88)/23)**2)

cases=[('Single',1,200),('Three',3,200),('Six',6,200),('Low resolution',6,80),('Same colour',2,200)]

def generate(path):
    import matplotlib.pyplot as plt
    from PIL import Image
    pages=[]
    for label,n,dpi in cases:
        fig,ax=plt.subplots(figsize=(5,3.5),dpi=dpi)
        fig.subplots_adjust(left=.22,bottom=.22,right=.92,top=.92)
        for i,(_,y) in enumerate(signals(n)):
            same=label=='Same colour'
            ax.plot(x,y,color=colors[0 if same else i],ls='--' if same and i else '-',lw=1.45)
        ax.set(xlim=(400,800),ylim=(-150,200),xticks=range(400,801,100),yticks=range(-150,201,50),xlabel='Wavelength (nm)',ylabel='CD (mdeg)')
        fig.canvas.draw()
        pages.append(Image.fromarray(np.asarray(fig.canvas.buffer_rgba())[:,:,:3]).resize((1000,700)))
        plt.close(fig)
    pages[0].save(path,save_all=True,append_images=pages[1:],resolution=200,quality=98)

def score(path):
    sys.path.insert(0,str(here.parents[1]/'Scientific_PDF_Cleaner_v2.1.3_Source/src/chiral_rag/spectra'))
    import auto
    results={}
    def collect(**event):
        if 'record' in event:
            a=event['record']
            results.setdefault(a['config']['page'],[]).extend(a['series'])
    auto.emit=collect
    auto.scan(str(path))
    with (here/'controlled.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['test','traces','extracted','within_5nm','mean_hit_percent'])
        for p,(label,n,_) in enumerate(cases,1):
            got=results.get(p,[])
            count=0;hits=[];used=set()
            for i,(peak,y) in enumerate(signals(n)):
                c=np.array(list(bytes.fromhex(colors[0 if label=='Same colour' else i][1:])))
                if not got:continue
                dist,s=min(((np.linalg.norm(c-np.array(list(bytes.fromhex(s['color'][1:])))),s) for s in got),key=lambda a:a[0])
                if dist>65:continue
                got_index=next(j for j,z in enumerate(got) if z is s)

                if got_index in used:continue
                used.add(got_index)
                px,py=np.array(s['points'],float).T
                count+=int(abs(px[np.nanargmax(py)]-peak)<=5)
                v=np.interp(x,px,py,left=np.nan,right=np.nan)
                hits.append(np.mean(abs(v-y)<=10))
            row=[label,n,len(got),count,round(sum(hits)*100/n,1)]
            print(row);w.writerow(row)

if __name__=='__main__':
    (generate if sys.argv[1]=='generate' else score)(Path(sys.argv[2]))
