import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worker, math
import cv2 as cv, numpy as np,sys, re, json
from functools import lru_cache
cv.setNumThreads(1)
@lru_cache(1)
def recognizer():
    import onnxruntime as ort
    opt=ort.SessionOptions()
    opt.intra_op_num_threads=2
    opt.inter_op_num_threads=1
    model=Path(__file__).resolve().parents[3]/'.spectra-libs/rapidocr_onnxruntime/models/ch_PP-OCRv4_rec_infer.onnx'
    if not model.is_file():
        from importlib.util import find_spec
        model=Path(find_spec('rapidocr_onnxruntime').origin).parent/'models'/model.name
    session=ort.InferenceSession(str(model),opt,providers=['CPUExecutionProvider'])
    return session,['']+session.get_modelmeta().custom_metadata_map['character'].splitlines()+[' ']

def read(im):
    if im.size==0:return ''
    session,chars=recognizer()
    h,w=im.shape
    if h<4 or w<2:return ''
    im=cv.copyMakeBorder(im,3,3,4,4,cv.BORDER_CONSTANT,value=255)
    x=cv.resize(im,(max(12,min(640,round(48*im.shape[1]/im.shape[0]))),48))
    ar=np.zeros((1,3,48,max(100,x.shape[1])),np.float32)
    ar[0,:,:,:x.shape[1]]=x.astype(np.float32)/127.5-1
    ids=session.run(None,{session.get_inputs()[0].name:ar})[0][0].argmax(1)
    return ''.join(chars[j] for i,j in enumerate(ids) if j and (not i or ids[i-1]!=j))

def blobs(mask,kx,ky):
    a=cv.morphologyEx(mask,cv.MORPH_OPEN,np.ones((ky,kx),np.uint8))
    return cv.connectedComponentsWithStats(a)[2][1:,:4].tolist()

def frames(gray):
    ink=(gray<158).astype('uint8')
    hs=blobs(ink,200,1)
    vs=blobs(ink,1,145)
    seen=[]
    for x,y,w,h in sorted(hs,key=lambda a:-a[1]):
        if h>12:continue
        for l,t,u,v in vs:
            if u>12 or abs(l-x)>16 or abs(t+v-y)>20:continue
            box=(l+u//2,t,x+w-1,y+h//2)
            if not .55<w/v<5 or any(abs(l-a)<20 and abs(y-b)<18 for a,b in seen):continue
            seen.append((l,y))
            yield box

def ticks(im,offset,vertical,check_minus=False):
    mask=(im<170).astype('uint8')
    if vertical:mask=cv.dilate(mask,np.ones((1,14),np.uint8))
    else:mask=cv.dilate(mask,np.ones((3,10),np.uint8))
    for x,y,w,h in cv.connectedComponentsWithStats(mask)[2][1:,:4]:
        if h<10 or w<12 or h>65 or w>154:continue
        if vertical and x+w<im.shape[1]-30:continue
        a=im[y:y+h,x:x+w]
        yy,xx=np.where(a<170)
        if not len(xx):continue
        s=read(a[yy.min():yy.max()+1,xx.min():xx.max()+1])
        if check_minus and re.fullmatch(r'\d+(?:\.\d+)?',s):
            # OCR can drop a detached mathematical minus. Require visible ink
            # at mid-height left of the digits; never infer a sign from slope.
            region=im[y:y+h,max(0,x-round(1.4*h)):x+w]
            components=cv.connectedComponentsWithStats((region<170).astype('uint8'))[2][1:]
            left,top,width,height,area=min(components,key=lambda item:item[0])
            if (len(components)>1 and width>h*.32 and height<=h*.28
                    and abs(top+height/2-h/2)<h*.19 and area>.55*width*height):
                s='-'+s
        yield round(offset+(y+h/2 if vertical else x+w/2),1),s

def labels(gray,box):
    l,t,r,b=box
    lo=max(0,l-55);top=max(0,t-20)
    return list(ticks(gray[b+6:b+52,lo:r+55],lo,False)),list(ticks(gray[top:b+20,max(0,l-110):l-6],top,True))
def words(a):
    mask=a<165
    rows=np.where(mask.any(axis=1))[0]
    for group in np.split(rows,np.where(np.diff(rows)>2)[0]+1):
        if not 9<=len(group)<=82:continue
        x=np.where(mask[group].any(axis=0))[0]
        for part in np.split(x,np.where(np.diff(x)>18)[0]+1):
            if len(part)>5:
                yield float((int(part[0])+int(part[-1]))/2),read(a[group[0]:group[-1]+1,part[0]:part[-1]+1])
def titles(g,box):
    l,t,r,b=box
    return list(words(g[b+7:b+142,l+10:r-10])),list(words(np.rot90(g[t+35:b-35,max(0,l-178):l-80],-1)))

def fit(raw,start,end):
    # Require three or more labels spanning the plot, with a single linear fit.
    pairs=[]
    for pos,s in raw:
        s=s.replace('−','-').replace('一','-').strip()
        if re.fullmatch(r'-?\d+(?:\.\d+)?',s) and start-10<=pos<=end+10:
            pairs.append((float(pos),float(s)))
    if len(pairs)<3:return
    x,y=np.array(sorted(pairs)).T
    if np.ptp(x)<.42*(end-start) or not (np.all(np.diff(y)>0) or np.all(np.diff(y)<0)):return
    m,c=np.polyfit(x,y,1)
    if max(abs(m*x+c-y))/abs(m)>max(4,.008*(end-start)):return
    return lambda p:round(float(m*p+c),6)

def palette(rgb):
    # Quantized dominant inks, then reject isolated lettering and legend swatches.
    h,w=rgb.shape[:2]
    pixels=rgb.reshape(-1,3).astype('int32')
    pixels=pixels[(np.ptp(pixels,axis=1)>45)|(pixels.max(axis=1)<70)]
    if not len(pixels):return []
    codes=(pixels//16)@np.array([256,16,1])
    peaks=np.bincount(codes).argsort()[::-1][:30]
    colors=[]
    for code in peaks:
        group=pixels[codes==code]
        if len(group)<w*.12:continue
        c=np.median(group,axis=0).astype(int)
        if any(np.linalg.norm(c-o)<70 for o in colors):continue
        mask=cv.inRange(rgb,tuple(map(int,c-35)),tuple(map(int,c+35)))
        stats=cv.connectedComponentsWithStats(mask)[2][1:]
        cols=np.where(mask.any(0))[0]
        if len(cols)<w*.34 or np.ptp(cols)<w*.58 or max(stats[:,2],default=0)<w*.08:continue
        colors.append(c)
    return ['#%02x%02x%02x'%tuple(c) for c in colors[:16]]

def panel(file,n,g,rgb,frame):
    l,t,r,b=frame
    xt,yt=labels(g,frame)
    xf=fit(xt,l,r)
    if not xf:
        left=max(l-55,0)
        xt=[(x+left,s) for x,s in words(g[b+6:b+85,left:r+55])]
        xf=fit(xt,l,r)
    if not xf:raise ValueError('横轴刻度不足或非线性')
    a,z=titles(g,frame)
    title=' '.join(s for _,s in a if re.search('[A-Za-z]',s))
    ylabel=' '.join(s for _,s in z if len(s)>2 and re.search('[A-Za-z]',s))
    if not re.search(r'wavelength|raman|cm.?1|wavenumber|energy|2θ|2theta|nm\b|frequency|ppm|binding|diffraction',title,re.I):
        raise ValueError('未识别光谱横轴')
    yf=fit(yt,t,b)
    if yf is None:
        top=max(0,t-20)
        wider=list(ticks(g[top:b+20,max(0,l-176):l-7],top,True,check_minus=True))
        yf=fit(wider,t,b)
    if not yf and (len(yt)>=2 or not re.search('raman|cm.?1|diffraction|2θ',title,re.I)):
        raise ValueError('纵轴刻度不足或非线性')
    if not yf:
        ylabel='相对高度 (渲染像素，含偏移)'
        yf=lambda y:b-y
    box=[l/4-1,t/4-1,r/4+1,b/4+1]
    try:lines=worker.paths(file,n,box)
    except Exception:lines=[]
    colors=[]
    if not lines:
        box=[(l+5)/4,(t+5)/4,(r-5)/4,(b-5)/4]
        colors=palette(rgb[t+5:b-5,l+5:r-5])
        if not colors:raise ValueError('无连续可分色曲线')
    x,y,u,v=[p*4 for p in box]
    f=dict(page=n,mode='vector' if lines else 'pixel',box=box,axes=[xf(x),xf(u),yf(v),yf(y)],
           colors=colors,tol=36,masks=[],units=title+' / '+(ylabel or '纵轴单位未知'),
           name='自动 · '+(ylabel+' '+title).strip()+f' · P{n} ({l//4},{t//4})')
    result=worker.run(dict(f,file=file,action='preview'),detected=lines,rendered=rgb)
    if not lines:
        result['series']=[s for s in result['series'] if s['coverage']>=.32]
        if not result['series']:raise ValueError('有效列过少')
        f['colors']=[s['color'] for s in result['series']]
    result.update(config=f,note='自动估读，未核验样品归属及完整性。'+f['units']+'。')
    return result

def emit(**kw):
    print(json.dumps(kw,allow_nan=False),flush=True)

def scan(file,only=None):
    recognizer()
    with worker.pdf.PdfDocument(file) as doc:
        for n in ([only] if only else range(1,len(doc)+1)):
            errors={}
            try:
                pg=doc[n-1]
                if math.prod(pg.get_size())>1500000:raise ValueError('页面过大')
                # Cheap first pass skips text-only pages.
                small=np.asarray(pg.render(scale=1.5,grayscale=True).to_pil())
                if len(blobs((small<205).astype('uint8'),60,1)) and len(blobs((small<205).astype('uint8'),1,48)):
                    rgb=np.asarray(pg.render(scale=4).to_pil().convert('RGB'))
                    gray=cv.cvtColor(rgb,cv.COLOR_RGB2GRAY)
                    for frame in list(frames(gray))[:24]:
                        try:emit(record=panel(file,n,gray,rgb,frame))
                        except Exception as exc:
                            k=str(exc)[:100]
                            errors[k]=errors.get(k,0)+1
                pg.close()
            except Exception as exc:errors[str(exc)[:100]]=1
            emit(page=n,total=len(doc),errors=errors)

if __name__=='__main__':
    scan(sys.argv[1],int(sys.argv[2]) if len(sys.argv)>2 else None)
