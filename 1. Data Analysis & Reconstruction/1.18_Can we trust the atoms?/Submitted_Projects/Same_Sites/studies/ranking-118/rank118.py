"""Does a label-free score rank the spacings that survive smoothing by their error? Repeated-scan truth from repeat-118, imported unchanged.
One row per raw nearest-neighbour spacing of a test frame. NumPy and SciPy only."""
import sys
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
HERE=Path(__file__).resolve().parent;sys.path.insert(0,str(HERE.parent/'repeat-118'))
import repeat118 as R
T=R.T;tool118=R.tool118;WIDTH=3.0;CAP=2.0
SCORES=('evidence','confidence','margin','tool','shift','change','agreement')
def frame_rows(img,shift,C):
    """state: measurable (both endpoints found after the starter's smoothing), lost, or excluded (truth undefined at an endpoint).
    kind: real (two different confirmed columns) or false. err is |smoothed spacing - spacing in the mean of the other frames| in px."""
    det=T.detect(img);sg=T.signals(det);e=sg['e'];lk=sg['link'];lab,col=R.label_sites(det['raw'],shift,C)
    lo,hi=np.percentile(img,[1,99]);scaled=(img-lo)/max(hi-lo,1e-12);raw=det['raw'];enh=det['enh']
    tool=tool118.score(sg['X'],tool118.model()) if len(e) else np.empty(0);rows=[]
    for k,(i,j) in enumerate(e):
        if sg['length'][k]<=T.LINK:continue
        r=dict(i=int(i),j=int(j),raw_px=float(sg['length'][k]))
        if lab[i]<0 or lab[j]<0:rows.append(dict(r,state='excluded'));continue
        real=bool(lab[i]==1 and lab[j]==1 and col[i]!=col[j]);r['kind']='real' if real else 'false'
        r['ref_px']=float(np.hypot(*(C['cols'][col[i]]-C['cols'][col[j]]))) if real else float('nan')
        if lk[i]<0 or lk[j]<0:rows.append(dict(r,state='lost'));continue
        a,b=enh[lk[i]],enh[lk[j]];d=float(np.hypot(*(a-b)))
        r.update(state='measurable',enh_px=d,err=abs(d-r['ref_px']) if real else float('nan'),err_raw=abs(r['raw_px']-r['ref_px']) if real else float('nan'),
            evidence=R.evidence(scaled,raw[i],raw[j],WIDTH),confidence=float(sg['X'][k,0]),margin=float(np.clip(sg['X'][k,1],-.25,1.75)),tool=float(tool[k]),
            shift=-float(max(np.hypot(*(raw[i]-a)),np.hypot(*(raw[j]-b)))),change=-abs(r['raw_px']-d),agreement=-float(sg['X'][k,2]))
        rows.append(r)
    return rows
def block_rows(get,b,first=None):
    C=R.consensus(get,b,first);info=dict(block=b,reference_frames=len(C['ref']),test_frames=len(C['test']),nodes=C['nodes'],confirmed=len(C['cols']))
    info['scored']=bool(len(C['ref'])>=15 and len(C['test'])>=3 and len(C['cols'])>=.95*C['nodes']);rows=[]
    if info['scored']:
        for k in C['test']:rows+=[dict(r,block=b,frame=k) for r in frame_rows(C['imgs'][k],C['shifts'][k],C)]
    return rows,info
def loss(rows):
    """error in px, capped at CAP; a false spacing has no reference and takes CAP"""
    return np.array([CAP if r['kind']=='false' else min(r['err'],CAP) for r in rows])
def curve(score,L):
    """mean loss of the retained spacings when the least trusted are dropped first; entry k-1 is the top k. Ties broken by a fixed shuffle."""
    rng=np.random.default_rng(118);o=np.lexsort((rng.random(len(L)),-np.asarray(score,float)));return np.cumsum(L[o])/np.arange(1,len(L)+1)
def aurc(score,L):return float(curve(score,L).mean())
def summary(rows,names=SCORES):
    L=loss(rows);rnd=float(L.mean());orc=aurc(-L,L);out=dict(n=len(L),false=int(sum(r['kind']=='false' for r in rows)),mean_loss=rnd,oracle=orc,scores={})
    for n in names:
        c=curve([r[n] for r in rows],L);a=float(c.mean())
        out['scores'][n]=dict(aurc=a,gain=(rnd-a)/(rnd-orc) if rnd>orc else float('nan'),at90=float(c[int(np.ceil(.9*len(L)))-1]),at80=float(c[int(np.ceil(.8*len(L)))-1]),at50=float(c[int(np.ceil(.5*len(L)))-1]))
    return out
