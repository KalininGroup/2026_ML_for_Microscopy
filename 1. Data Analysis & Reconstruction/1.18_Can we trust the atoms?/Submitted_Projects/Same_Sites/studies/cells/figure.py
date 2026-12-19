"""Plot two illustrative successes and failures with the same reference convention."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).parent.resolve()))
from libcell import *
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
import matplotlib.patheffects as effects
from matplotlib.patches import Circle
rows=[x for x in read(out/'cells.csv')if x['tag']=='unet' and int(x['exact'])]
yes=[x for x in rows if int(x['strict_switch'])and max(float(x['raw_err']),float(x['smooth_err']))<=10]
no=[x for x in rows if not int(x['switch_within']) and float(x['smooth_err'])>10]
assert yes and no
cells=get(here/'cells.json')
points=npz(base/'unet.npz')
truth=npz(base/'reference.npz')
images=npz(base/'images.npz')
fig=Figure(figsize=(14,8.35),facecolor='#f8f6f1')
FigureCanvasAgg(fig)
ink='#10363b';teal='#076c68';rust='#a34025';slate='#3c5559'
def t(x,y,z,sz=13,c=ink,b=False,**kw):
    fig.text(x,y,z,fontsize=sz,color=c,fontweight='bold'if b else 'normal',**kw)
t(.043,.947,'SAME SITES     /     1.18      •      Sm-BFO     /     U-NET',11,teal,True)
t(.043,.883,'Does the closest corner have to stay closest?',24,b=True)
t(.043,.837,'Both examples kept the same five site identities. The displacement runs from the four-corner mean to the centre.',13)
for panel,(subset,title,c)in enumerate([(yes,'Closest corner changed · both reads passed',teal),(no,'Closest corner stayed · filtered read failed',rust)]):
    row=subset[(len(subset)-1)//2]
    f=row['image'];idx=next(i for i,rec in enumerate(cells)if rec['image_id']==f);j=cells[idx]['unit_rows'].index(int(row['cell']))
    m=cells[idx]['vertices'][j]
    pred=npz(out/('unet-'+f+'.npz'))
    center=int(row['center'])
    a=block(points,'raw',idx,'r')[pred['raw'][center],:2]
    b=block(points,'sm',idx,'b')[pred['filtered'][center],:2]
    y=block(truth,'values',idx)[m[4:]+m[:4]]
    img=block(images,'values',idx).reshape(images['shape'][idx])
    pm=float(row['scale'])
    x=.043+panel*.48
    t(x,.762,title,15,c,True)
    t(x,.720,f+"   /   unit "+row['cell']+"   /   "+str(pm)+" pm per pixel",11,slate)
    ax=fig.add_axes([x,.32,.222,.372])
    vmin,vmax=np.percentile(img,[.5,99.5])
    ax.imshow(img,cmap='gray',vmin=vmin,vmax=vmax,interpolation='nearest')
    ox,oy=y[0];sz=440/pm
    ax.set(xlim=(ox-sz,ox+sz),ylim=(oy+sz,oy-sz));ax.axis('off')
    style=[effects.Stroke(linewidth=3.4,foreground='#071a20'),effects.Normal()]
    ax.plot(*y[[1,2,3,4,1]].T,color='#ffffff',lw=.8,alpha=.86,path_effects=style)
    ax.plot(*y.T,linestyle='none',marker='+',ms=10,mew=1.6,color='white',path_effects=style)
    for k,item in enumerate([a,b]):
        near=1+int(np.argmin(norm(item[1:]-item[0])))
        col=('#ffcf3d','#38f1ff')[k]
        ax.plot(*item[[0,near]].T,lw=2.3,color=col,linestyle='--'if k else '-',path_effects=style)
        ax.plot(*item[near],marker='s'if k else 'o',ms=17 if k else 12,markeredgewidth=2.,mfc='none',mec=col,path_effects=style)
    v=fig.add_axes([x+.251,.342,.191,.32])
    ry=xy_shift(y)*pm
    off=np.array([xy_shift(a)*pm-ry,xy_shift(b)*pm-ry])
    radius=max(25,5*np.ceil((np.abs(off).max()+4)/5))
    v.set(xlim=(-radius,radius),ylim=(radius,-radius),aspect='equal',facecolor='#fffefa')
    v.add_patch(Circle((0,0),10,fc='#d0e9df',ec=teal,lw=1,fill=True,alpha=.8))
    v.axvline(0,color='#9cadaa',lw=.65);v.axhline(0,color='#9cadaa',lw=.65)
    v.plot(0,0,marker='+',color=ink,ms=10,mew=1.7)
    for pt,col,mark,ms in zip(off,['#a96300','#095cbc'],['o','s'],[10,7]):
        v.plot(*pt,marker=mark,color=col,ms=ms,mfc='none',mew=2.1)
    v.tick_params(colors=slate,labelsize=9)
    for edge in v.spines.values():edge.set_edgecolor('#c6d6d3')
    v.set_title('Vector error (pm)',fontsize=11,color=ink,pad=7)
    t(x,.257,'Raw   '+format(float(row['raw_err']),'.2f')+' pm     /     Smoothed   '+format(float(row['smooth_err']),'.2f')+' pm',14,ink,True)
    t(x,.215,f'{len(subset):,} cells met this description.',11,slate)
    print(f,row['cell'],len(subset))
t(.043,.145,'Circle   Raw      /      Square   Smoothed      /      Green disk   Error within 10 pm of the fitted vector',12,teal,True)
t(.043,.098,'Image lines point to the nearest of four corners at each read. White crosses mark the supplied fitted sites. Positive y points down.',11,slate)
t(.043,.057,'Raw windows from Ghosh et al., Zenodo 4555979. The 10 pm tolerance is a study choice. The examples are illustrative.',10,slate)
fig.savefig(here/'Cells.png',dpi=116)
