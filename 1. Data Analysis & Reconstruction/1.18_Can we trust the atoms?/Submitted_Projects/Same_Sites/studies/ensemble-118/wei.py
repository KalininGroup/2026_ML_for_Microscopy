"""Run afterwards, no rule: where does the ensemble lose coverage on the Wei images? Per image: the median reference column spacing in px,
and the share of reference spacings measured by the starter, by the ensemble detector with the vote switched off, by the mean map at a
cutoff of 1.0 without a vote, and by the ensemble with the vote. Also the spacing estimated without labels from the starter's detections (rescale.py uses it).
The same spacing is given for the procedural images the networks were trained on and for the ten experimental frames.
Usage: python -E -B wei.py   (needs the GPU; writes wei.json)"""
import json,sys
import numpy as np
from scipy.spatial import cKDTree
import ens118 as E
sys.path[:0]=[str(E.ROOT/'method-118'),str(E.ROOT/'benchmark'/'study')]
import common as C, score as SC
def cohort(which):
    inp=E.ROOT/'identity'/'inputs'/which;im=C.rd(inp/'images.npz');ref=C.rd(inp/'reference.npz');out=[]
    for i in range(len(im['shape'])):
        yield im['values'][im['cut'][i]:im['cut'][i+1]].reshape(im['shape'][i]).astype(float),ref['values'][ref['cut'][i]:ref['cut'][i+1]].astype(float)
def spacing(xy):return float(np.median(cKDTree(xy).query(xy,k=2)[0][:,1])) if len(xy)>2 else float('nan')
def measured(p,xy,e):
    if not len(p):return 0
    ix,_=SC.matching.match(p,xy,2.);asg=np.full(len(xy),-1);asg[ix[:,1]]=ix[:,0];return int(((asg[e[:,0]]>=0)&(asg[e[:,1]]>=0)).sum())
ms=E.load(E.HERE/'weights-synthetic.pt');out={'spacing_px':{}}
for which in('synthetic','experimental','wei'):
    s=[spacing(xy) for _,xy in cohort(which)];s=np.array(s)[np.isfinite(s)];out['spacing_px'][which]=dict(images=len(s),p5=float(np.quantile(s,.05)),median=float(np.median(s)),p95=float(np.quantile(s,.95)))
rows=[];ARMS=('starter','no_vote','mean_only','ensemble')
for i,(x,xy) in enumerate(cohort('wei')):
    e=SC.edges(xy)
    if not len(e):continue
    maps=np.stack([E.norm(d) for d in E.apply(ms,x)]);A=E.arms(x,maps,*E.DET);r=dict(image=i,spacing_px=spacing(xy),spacings=len(e))
    A['no_vote']=E.arms(x,maps,E.DET[0],0.)['ensemble'];st=np.asarray(A['starter'],float).reshape(-1,2);r['starter_spacing_px']=spacing(st)
    for a in ARMS:r[a]=measured(np.asarray(A[a],float).reshape(-1,2),xy,e)
    rows.append(r)
lo,hi=out['spacing_px']['synthetic']['p5'],out['spacing_px']['synthetic']['p95'];groups={}
for name,sel in(('below the training range',lambda r:r['spacing_px']<lo),('inside the training range',lambda r:lo<=r['spacing_px']<=hi),('above the training range',lambda r:r['spacing_px']>hi)):
    g=[r for r in rows if sel(r)];n=sum(r['spacings'] for r in g)
    groups[name]=dict(images=len(g),spacings=n,**{a:(sum(r[a] for r in g),round(100*sum(r[a] for r in g)/max(n,1),1)) for a in ARMS})
q=np.array([r['starter_spacing_px']/r['spacing_px'] for r in rows]);out['label_free_spacing']=dict(median_ratio_to_reference=float(np.median(q)),within_10_percent=int((abs(q-1)<=.1).sum()),images=len(q),outside_range_by_reference=int(sum(not lo<=r['spacing_px']<=hi for r in rows)),outside_range_by_estimate=int(sum(not lo<=r['starter_spacing_px']<=hi for r in rows)))
out.update(training_range_px=[lo,hi],groups=groups,rows=rows,note='run after the registered test; no rule')
(E.HERE/'wei.json').write_text(json.dumps(out,indent=1));print(json.dumps({k:v for k,v in out.items() if k!='rows'},indent=1))
