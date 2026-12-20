"""Isolated spectrum worker. Coordinates are PDF points from the top left."""
import sys, json, io, base64, math
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
sys.path.insert(0,str(Path(__file__).resolve().parents[3]/'.spectra-libs'))
import pypdfium2 as pdf
import numpy as np
from calibration import PlotCalibration,YAxisConfig
from extraction import extract_series,SeriesConfig

def paths(file,n,box):
    import pdfplumber
    with pdfplumber.open(file,pages=[n]) as doc:
        segs=[]
        for a in doc.pages[0].within_bbox(box).curves:
            pts=a['pts']
            if len(pts)<8 or any(s[0]!='l' for s in a['path'][1:]):continue
            if pts[-1][0]<pts[0][0]:pts=pts[::-1]
            if any(q[0]<p[0] for p,q in zip(pts,pts[1:])):continue
            c=a['stroking_color']
            if isinstance(c,(float,int)):c=(c,)*3
            if not c or len(c)!=3:continue
            color='#%02x%02x%02x'%tuple(round(255*t) for t in c)
            segs.append((color,pts,a.get('dash')))
        result=[]
        for color,pts,dash in sorted(segs,key=lambda s:s[1][0][0]):
            for old in result:
                if old[0]==color and old[2]==dash and math.dist(old[1][-1],pts[0])<.01:
                    old[1].extend(pts[1:])
                    break
            else:result.append((color,list(pts),dash))
        return [(c,p) for c,p,_ in result if len(p)>=30 and p[-1][0]-p[0][0]>.48*(box[2]-box[0])]

def run(q, detected=None, rendered=None):
    file,n=q['file'],int(q['page'])
    with pdf.PdfDocument(file) as doc:
        if not 1<=n<=len(doc):raise ValueError('页码超出范围')
        pg=doc[n-1]
        w,h=pg.get_size()
        if w*h>1800000:raise ValueError('页面过大')
        if q['action']=='page':
            buf=io.BytesIO()
            pg.render(scale=2).to_pil().save(buf,'PNG')
            return dict(image=base64.b64encode(buf.getvalue()).decode(),pages=len(doc))
        l,t,r,b=box=list(map(float,q['box']))
        if not (0<=l<r<=w and 0<=t<b<=h and min(r-l,b-t)>5):raise ValueError('请在原图中框选完整坐标区')
        x0,x1,y0,y1=map(float,q['axes'])
        if not all(map(math.isfinite,[x0,x1,y0,y1])) or x0==x1 or y0==y1:raise ValueError('坐标范围无效')
        mode=q['mode']
        note=''
        try:lines=[] if mode=='pixel' else (detected if detected is not None else paths(file,n,box))
        except Exception:
            lines=[]
            note='路径解析失败。'
        if lines:
            mode='vector'
        else:
            if mode=='vector':raise ValueError(note+'无符合条件的完整折线，请扩大框选范围或改用取色')
            mode='pixel'
            colors=q['colors']
            if not 1<=len(colors)<=20:raise ValueError(note+'未选取颜色，请在图中点击曲线后重试')
            tol=int(q['tol'])
            if rendered is not None:
                ar=rendered[round(t*4):round(b*4),round(l*4):round(r*4)].copy()
                raw=ar.copy()
                import cv2
                for color in colors:
                    c=np.array(list(bytes.fromhex(color[1:])))
                    mask=cv2.inRange(ar,tuple(map(int,c-tol)),tuple(map(int,c+tol)))
                    _,ids,stats,_=cv2.connectedComponentsWithStats(mask)
                    small=(stats[:,2]<max(8,ar.shape[1]*.022)) | ((stats[:,3]<12) & (stats[:,2]<ar.shape[1]*.18))
                    # Printed black labels are often longer than fragments of a colored trace.
                    if max(c)<75:
                        small |= stats[:,2]<max(32,ar.shape[1]*.08)
                    small[0]=False
                    ar[small[ids]]=255
            else:
                im=pg.render(scale=4).to_pil().convert('RGB')
                ar=np.asarray(im.crop(tuple(round(v*4) for v in box)))
                raw=ar
            H,W=ar.shape[:2]
            if not 1<=tol<=100:raise ValueError('容差范围 1–100')
            cfg=[SeriesConfig(c,'',tuple(bytes.fromhex(c[1:])),tol,'y') for c in colors]
            cal=PlotCalibration(0,0,W-1,H-1,0,W-1,{'y':YAxisConfig('y','',0,H-1)})
            masks=[tuple(round((v-o)*4) for v,o in zip(m,(l,t,l,t))) for m in q.get('masks',[])]
            a=extract_series(ar,cal,cfg,exclusion_regions=masks,max_interpolation_gap=0)
            lines=[(c,[(l+x*(r-l)/(W-1),b-y*(b-t)/(H-1) if np.isfinite(y) else None) for x,y in zip(a.x,a.series[c])]) for c in colors]
        series=[]
        for c,p in lines:
            data=[[round(x0+(x-l)*(x1-x0)/(r-l),6),None if y is None else round(y0+(b-y)*(y1-y0)/(b-t),6)] for x,y in p]
            good=sum(y is not None for x,y in data)
            series.append(dict(color=c,points=data,count=good,coverage=round(good/len(data),3) if mode=='pixel' else None))
        if not any(s['count'] for s in series):raise ValueError('没有匹配点，请重新取色')
        if mode=='pixel':
            from linepilot import compare
            compare(raw,series,q['axes'],masks)
        return dict(engine=mode,series=series,note=note)
if __name__=='__main__':
    try:print(json.dumps(run(json.load(sys.stdin)),allow_nan=False))
    except Exception as exc:print(json.dumps(dict(error=str(exc))))
