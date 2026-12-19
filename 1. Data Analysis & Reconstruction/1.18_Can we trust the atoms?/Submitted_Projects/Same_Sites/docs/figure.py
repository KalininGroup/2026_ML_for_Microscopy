"""Rebuild the figure in the README from the archived tables."""
from pathlib import Path
import csv
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[1]
def rows(p):
    with p.open(encoding='utf-8-sig',newline='')as f:return list(csv.DictReader(f))
ink='#112f43';accent='#04726d';orange='#b34325';ivory='#f7f6f0'
fig=plt.figure(figsize=(11,4.62),facecolor=ivory)
def text(x,y,s,size=11,weight='normal',color=ink,**kw):
    fig.text(x,y,s,fontsize=size,weight=weight,color=color,**kw)
from scipy.ndimage import gaussian_filter
folder=root/'studies/benchmark/evidence/atoms/results/experimental'
n='particlelocseg-experimental-00003-original'
def records(f):return [r for r in rows(folder/f) if r['image_id']==n]
v=records('frames.csv')[0]
sites={int(r['site']):(float(r['x']),float(r['y']))for r in records('sites.csv')}
lost=[(sites[int(r['site_a'])],sites[int(r['site_b'])])for r in records('pairs.csv')if r['raw_bias_px']!=''and r['smooth_bias_px']=='']
assert len(lost)==7
missing=[sites[int(r['site'])] for r in records('sites.csv') if int(r['raw_index'])>=0 and int(r['smooth_index'])<0]
assert len(missing)==6
with np.load(root/'studies/benchmark/evidence/atoms-exp/images'/(n+'.npz'),allow_pickle=False)as data:x=data['image'].astype(float)
text(.035,.915,'SAME SITES     /     STEM     /     EXPERIMENTAL FRAME 03',10,'bold',accent)
text(.035,.81,'One passing image, seven missing spacings',22,'bold')
for i,(data,label) in enumerate([(x,'Raw image'),(gaussian_filter(x,1),'Smoothed image')]):
    ax=fig.add_axes([.035+.291*i,.145,.268,.588])
    ax.imshow(data,cmap='gray',vmin=np.percentile(x,1),vmax=np.percentile(x,99.9))
    for edge in lost:
        ax.plot(*np.array(edge).T,color='#ffc94c',linewidth=2,marker='o',ms=4,mec='#402912',mew=.7)
    if i:
        ax.scatter(*np.array(missing).T,facecolors='none',edgecolors='#23f1dc',linewidths=2,s=122)
    ax.axis('off')
    text(.045+.291*i,.091,label,11,'bold')
text(.63,.662,'Smoothed detection F1',11,'bold',accent)
text(.63,.537,f"{float(v['f1']):.3f}",32,'bold')
text(.63,.468,'The challenge threshold is 0.80.',10)
text(.63,.359,'Reference spacings still measurable',11,'bold',accent)
text(.63,.24,f"{v['shared_edges']} of {v['raw_edges']}",28,'bold')
text(.63,.145,'Gold lines mark lost pairs. Teal rings\nmark the six missing endpoint matches.',10.4,linespacing=1.5)
text(.035,.02,'Eliasson, ParticleLocSeg  /  CC BY 4.0  /  Gaussian filter, σ = 1 px  /  Reference overlay shown for evaluation',8.4)
fig.savefig(root/'docs/overview.png',dpi=145)
