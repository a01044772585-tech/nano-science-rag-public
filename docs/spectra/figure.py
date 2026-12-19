# Claim: Locating a peak does not imply complete recovery of a trace.
# Quantitative grid: CD peak shifts, raster coverage, Raman alignment, controlled stress test.
# Two-column 183 mm, editable vector text. No fitted uncertainty for deterministic paired data.
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
root=Path(__file__).resolve().parent
def rows(name):
    with (root/name).open() as f:return list(csv.DictReader(f))
data=rows('peaks.csv')
stress=rows('controlled.csv')
def vals(name,key):
    return np.array([float(v[key]) for v in data if v['figure']==name])
ink='#213743';teal='#087F80';orange='#C65C24';grey='#647889'
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['DejaVu Sans','Arial'],
    'font.size':7.4,'axes.labelsize':7.6,'xtick.labelsize':7,'ytick.labelsize':7,
    'svg.fonttype':'none','pdf.fonttype':42,'axes.spines.right':False,'axes.spines.top':False,
    'axes.linewidth':.65,'axes.edgecolor':ink,'axes.labelcolor':ink,'text.color':ink,
    'xtick.color':ink,'ytick.color':ink,'legend.frameon':False,'legend.fontsize':7,
    'xtick.major.size':2.8,'ytick.major.size':0,'xtick.major.width':.6})
fig,axs=plt.subplots(2,2,figsize=(183/25.4,126/25.4))
fig.subplots_adjust(left=.116,right=.97,top=.864,bottom=.113,wspace=.435,hspace=.69)
a,b,c,d=axs.flat
for ax,letter,title in zip(axs.flat,'abcd',['CD peak displacement','Raster CD coverage','Raman peak positions','Controlled raster recovery']):
    ax.text(-.255,1.235,letter,transform=ax.transAxes,weight='bold',size=10)
    ax.text(0,1.235,title,transform=ax.transAxes,weight='bold',size=8.6)
    ax.set_axisbelow(True)
    ax.grid(axis='x',color='#dce4e7',lw=.55)
    ax.spines['left'].set_visible(False)
def key(ax,colours,labels):
    proxies=[Line2D([],[],color=k,ls='none',marker=m,ms=4.5) for k,m in zip(colours,['o','D'])]
    ax.legend(proxies,labels,loc='lower left',bbox_to_anchor=(-.02,1.025),ncol=2,
              handletextpad=.24,borderaxespad=0,columnspacing=1.3,handlelength=1)
def pair(ax,L,R,colors,labels,ys):
    if ax is not a:ax.hlines(ys,np.minimum(L,R),np.maximum(L,R),lw=1.2,color='#b7c7cd')
    for x,k,m in zip([L,R],colors,['o','D']):
        offset=np.where(np.isclose(L,R),(.12 if m=="o" else -.12),0) if ax is b else 0
        ax.scatter(x,ys+offset,s=20,marker=m,color=k,zorder=3,edgecolors='white',lw=.45)
    key(ax,colors,labels)
y=np.arange(5)[::-1]
for ax in [a,b]:
    ax.set_yticks(y,['Black','Red','Blue','Green','Olive'])
    ax.set_ylim(-.6,4.6)
pair(a,vals('S25a','delta'),vals('S26a','delta'),[orange,teal],['S25a raster','S26a vector'],y)
a.set(xlim=(-1.6,.05),xticks=[-1.5,-1,-.5,0],xlabel='Automatic minus reference (nm)')
a.axvline(0,lw=.7,color=grey)
pair(b,100*vals('S25a','auto_points')/vals('S25a','columns'),100*vals('S25a','reference_points')/708,
     [orange,grey],['Automatic','Manual settings'],y)
b.set(xlim=(0,104),xticks=np.arange(0,101,20),xlabel='Columns with a value (%)')
order=np.arange(10)
pair(c,vals('S33','automatic'),vals('S33','reference'),[teal,grey],['Automatic','Manual settings'],order)
c.set_yticks(order,[str(i) for i in range(10,0,-1)])
c.set(xlim=(996.7,1001),xticks=range(997,1002),ylim=(-.7,9.7),xlabel='Raman shift (cm⁻¹)',ylabel='S33 trace')
hits=[float(t['mean_hit_percent']) for t in stress]
d.barh(y,hits,height=.52,color=[teal]+[orange]*4)
d.set_yticks(y,['One trace','Three','Six','Six, low res.','Same ink'])
d.set(xlim=(0,104),xticks=np.arange(0,101,20),ylim=(-.6,4.6),xlabel='Reference points recovered (%)')
d.text(0,1.065,'Missing points count as misses',transform=d.transAxes,size=7,color=grey)
fig.canvas.draw()
try:
    from audit_panel_alignment import require_matplotlib_panel_alignment
except ImportError:
    print('Optional Nature figure layout auditor unavailable')
else:
    require_matplotlib_panel_alignment(fig,json_out=str(root/'alignment.json'),
        tolerance_pt=1.5,gutter_tolerance_pt=1.5,strict=True)
fig.savefig(root/'validation.svg')
fig.savefig(root/'validation.pdf')
fig.savefig(root/'validation.png',dpi=600)
fig.savefig(root/'validation.tiff',dpi=600,pil_kwargs={'compression':'tiff_lzw'})
plt.close(fig)
