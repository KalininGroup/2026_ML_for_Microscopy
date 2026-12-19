"""The ranking of ranking-118 on the ten experimental frames, against fitted references. Scores, loss and curve are imported unchanged.
One row per raw nearest-neighbour spacing. NumPy and SciPy only."""
import sys,json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
sys.path[:0]=[str(ROOT/'ranking-118'),str(ROOT/'benchmark'/'study')]
import rank118 as K
import matching
R=K.R;T=K.T;tool118=K.tool118;WIDTH=K.WIDTH;DEV_SPACING=18.076473654337835;MATCH=2.0
NAMES=('evidence','evidence_scaled','confidence','margin','tool')
def rd(p):
    with np.load(p,allow_pickle=False) as v:return {k:v[k] for k in v.files}
def load():
    inp=ROOT/'identity'/'inputs'/'experimental';ref=rd(inp/'reference.npz');im=rd(inp/'images.npz');out=[]
    for i,shape in enumerate(im['shape']):
        out.append((im['values'][im['cut'][i]:im['cut'][i+1]].reshape(shape).astype(float),ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float)))
    return out
def edges(xy):
    """reference nearest-neighbour spacings, the rule of evidence-118/frames.py"""
    d,ix=cKDTree(xy).query(xy,k=min(len(xy),5));out=set()
    for i in range(len(xy)):
        for dd,j in zip(d[i,1:],ix[i,1:]):
            if dd==d[i,1]:out.add((min(i,int(j)),max(i,int(j))))
    return np.array(sorted(out),int).reshape(-1,2)
def selftest(frames):
    """archived counts from the detections this study uses: reference spacings measurable raw and smoothed, extra detections raw and smoothed"""
    c=dict(reference=0,raw=0,smoothed=0,extra_raw=0,extra_smoothed=0)
    for img,xy in frames:
        det=T.detect(img);e=edges(xy);c['reference']+=len(e)
        for name,p in(('raw',det['raw']),('smoothed',det['enh'])):
            ix,_=matching.match(p,xy,MATCH);asg=np.full(len(xy),-1);asg[ix[:,1]]=ix[:,0]
            c[name]+=int(((asg[e[:,0]]>=0)&(asg[e[:,1]]>=0)).sum());c['extra_'+name]+=len(p)-len(ix)
    return c
def frame_rows(img,xy):
    """state: measurable (both raw endpoints have a partner within 1 px after the starter's smoothing) or lost.
    kind: real (both raw endpoints matched to fitted reference columns within 2 px) or false. err is |smoothed spacing - fitted reference spacing| in px."""
    det=T.detect(img);sg=T.signals(det);e=sg['e'];lk=sg['link'];raw=det['raw'];enh=det['enh']
    ix,_=matching.match(raw,xy,MATCH);col=np.full(len(raw),-1);col[ix[:,0]]=ix[:,1]
    lo,hi=np.percentile(img,[1,99]);scaled=(img-lo)/max(hi-lo,1e-12)
    nn=cKDTree(raw).query(raw,k=2)[0][:,1];spacing=float(np.median(nn));w2=WIDTH*spacing/DEV_SPACING
    tool=tool118.score(sg['X'],tool118.model()) if len(e) else np.empty(0);rows=[]
    for k,(i,j) in enumerate(e):
        if sg['length'][k]<=T.LINK:continue
        real=bool(col[i]>=0 and col[j]>=0);r=dict(i=int(i),j=int(j),raw_px=float(sg['length'][k]),kind='real' if real else 'false')
        r['ref_px']=float(np.hypot(*(xy[col[i]]-xy[col[j]]))) if real else float('nan')
        if lk[i]<0 or lk[j]<0:rows.append(dict(r,state='lost'));continue
        d=float(np.hypot(*(enh[lk[i]]-enh[lk[j]])))
        r.update(state='measurable',enh_px=d,err=abs(d-r['ref_px']) if real else float('nan'),
            evidence=R.evidence(scaled,raw[i],raw[j],WIDTH),evidence_scaled=R.evidence(scaled,raw[i],raw[j],w2),
            confidence=float(sg['X'][k,0]),margin=float(np.clip(sg['X'][k,1],-.25,1.75)),tool=float(tool[k]))
        rows.append(r)
    return rows,dict(raw_detections=len(raw),median_raw_spacing_px=spacing,scaled_width_px=w2)
