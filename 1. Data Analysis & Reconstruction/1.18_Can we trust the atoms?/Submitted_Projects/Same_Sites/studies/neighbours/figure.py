"""Replot three deterministic examples from the audit gallery as a figure."""
from pathlib import Path
import os,json,base64
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.patheffects as effects
here=Path(__file__).parent.resolve()
a=(here/'Inspect.html').read_text(encoding='utf8')
data=json.JSONDecoder().raw_decode(a.split('const data=',1)[1])[0]
ink='#14363c'
paper='#faf9f5'
teal='#136c71'
panels=[('no_reference','No reference in reach'),('missing_competitor','A closer site had no match'),('ordering','A different site was nearest')]
fig=Figure(figsize=(14,6.65),facecolor=paper)
FigureCanvasAgg(fig)
def t(x,y,z,sz,col=ink,bold=False,**kw):
    fig.text(x,y,z,fontsize=sz,color=col,fontweight='bold'if bold else 'normal',**kw)
t(.036,.932,'SAME SITES     /     1.18      •      WEI     /     U-NET',11,teal,True)
t(.036,.855,'Why the original pair failed',25,bold=True)
t(.036,.80,'Each gold line joins two raw detections. The reference marks show why the pair failed one of the first two checks.',13)
halo=[effects.Stroke(linewidth=3.0,foreground='#071419'),effects.Normal()]
for i,(reason,title)in enumerate(panels):
    item=next(z for z in data if z['why']==reason)
    x=.036+.318*i
    t(x,.728,title,13,bold=True)
    t(x,.688,item['id']+'   /   pair '+str(item['edge'])+'   /   '+str(item['n'])+' px window',10,teal)
    ax=fig.add_axes([x,.143,.292,.523])
    n=item['n']
    img=np.frombuffer(base64.b64decode(item['image']),dtype=np.uint8).reshape(n,n)
    ax.imshow(img,cmap='gray',vmin=0,vmax=255,interpolation='nearest')
    def line(v,c,**kw):
        if len(v):ax.plot(*np.array(v).T,color=c,lw=1.6,path_effects=halo,**kw)
    def marks(v,c,m,size):
        if len(v):ax.scatter(*np.array(v).T,edgecolors=c,s=size,facecolors='none',marker=m,linewidths=1.4,zorder=4,path_effects=halo)
    line(item['pair'],'#ffcc39')
    for s in item['closer']:line(s,'#ff8480',linestyle='dashed')
    marks(item['pair'],'#ffcc39','o',175)
    for v,c,marker,size in [(item['labels'],'#65ecff','+',9),(item['missing'],'#ff8480','x',9)]:
        if v:ax.plot(*np.array(v).T,color=c,linestyle='none',marker=marker,ms=size,mew=1.6,path_effects=halo,zorder=5)
    ax.set(xlim=(-.5,n-.5),ylim=(n-.5,-.5));ax.axis('off')
t(.036,.079,'Cyan +   Reference site         Red ×   No raw match         Dashed line   Closer reference neighbour',12,ink,True)
t(.036,.028,'Raw views from Wei et al.  •  Each window uses its own display contrast. Crosses denote annotations, not physical ground truth.',10,teal)
fig.savefig(here/'Examples.png',dpi=122)
