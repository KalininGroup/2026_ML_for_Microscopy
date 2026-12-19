"""Paired-map metrics on a single movie. Input is (frame, site, yx), missing = NaN."""
import numpy as np
from scipy.optimize import linear_sum_assignment as lsa
def validate(y,v,n):
    if not (isinstance(y,np.ndarray) and isinstance(v,np.ndarray)
            and v.ndim==2 and v.shape[0]==n and y.shape==(*v.shape,2)
            and v.dtype==bool and y.dtype.kind=='f'
            and np.isnan(y[~v]).all() and np.isfinite(y[v]).all()
            and ((y[v]>=0)&(y[v]<=255)).all()):
        raise ValueError("Invalid prediction shape, mask, dtype, range or missing value")
    return y.astype(float)
def pair(a):
    return a[::2]&a[1::2]
def maximum(a):
    return lsa(a,maximize=True)
def score(meta,y,p):
    n,g,_=y.shape
    d=np.linalg.norm(y[:,:,None]-p[:,None],axis=-1)
    v=np.isfinite(p[...,0])
    present=np.isfinite(y[...,0])
    t=pair(present)
    q=pair(v)
    any_q=v[::2]|v[1::2]
    frame=d<=4.
    hit=pair(frame)
    # First optimize the number of hit pairs. Smaller terms only break ties.
    denom=1+n*max(1,g)
    reward=hit.sum(0)+frame.sum(0)/denom-np.where(frame,d,0).sum(0)/(5*denom**2)
    a,b=maximum(reward)
    bound=hit[:,a,b].any(0)
    a,b=a[bound],b[bound]
    tp=hit[:,a,b].sum()
    available=(q[:,b]&t[:,a]).sum()
    loc=sum(h[maximum(h.astype(int))].sum() for h in hit)
    r=dict(movies=1,truth=t.sum(),claims=any_q.sum(),partial=any_q.sum()-q.sum(),
           hit=tp,covered=available,local=loc,tracks=g,active=v.any(0).sum(),
           missed=g-len(a),extra=v.any(0).sum()-len(a),blank_claims=any_q.sum() if g==0 else 0,
           blank=int(g==0),clean=int(g==0 and not v.any()),gap_sites=0,reacquired=0,gap_filled=0,
           move=0,retained=0,replace=0,joined=0,observable=0,corresponding=0,
           shared=0,linked=0,switches=0,id_changes=0)
    # Diagnostic local pair matches only. Memory persists through missed settings.
    last_site,last_id={},{}
    for h,ds in zip(hit,np.maximum(d[::2],d[1::2])):
        ii,jj=maximum(h.astype(float)-np.where(h,ds,0)/(5*(g+1)))
        for i,j in zip(ii,jj):
            if h[i,j]:
                r['switches']+=int(last_site.get(i,j)!=j)
                r['id_changes']+=int(last_id.get(j,i)!=i)
                last_site[i],last_id[j]=j,i
    k,m,kind=meta['k'],meta['mid'],meta['kind']
    def bridge(i,left,right,span=3):
        return bool((hit[max(0,left-span):left,i].any(0)&hit[right:right+span,i].any(0)).any())
    if kind=='move':
        r.update(move=k,retained=sum(bridge(i,m,m) for i in range(k)))
    if kind=='replace':
        before=hit[:m,:k].any(0)
        after=hit[m:,k:].any(0)
        r.update(replace=k,joined=(before & after.any(0)).any(1).sum(),
                 observable=(before.any(1)&after.any(1)).sum(),
                 corresponding=(before & after).any(1).sum())
    if kind=='sweeps':
        shared=np.flatnonzero(t[:m].any(0)&t[m:].any(0))
        r.update(shared=len(shared),linked=sum(bridge(i,m,m,m) for i in shared))
    for i,start,end in meta['gaps']:
        r['gap_sites']+=1
        r['reacquired']+=bridge(i,start,end)
        r['gap_filled']+=v[2*start:2*end,b[a==i]].sum()
    return {key:int(value) for key,value in r.items()}

def ratios(r):
    def div(x,y): return x/y if y else None
    h,rp,gt=r['hit'],r['claims'],r['truth']
    return dict(f1=div(2*h,rp+gt),precision=div(h,rp),recall=div(h,gt),
                coverage=div(r['covered'],gt),abstention=div(gt-r['covered'],gt),
                retention=div(r['retained'],r['move']),false_join=div(r['joined'],r['replace']),
                reacquisition=div(r['reacquired'],r['gap_sites']),common_rate=div(r['linked'],r['shared']),
                fp=rp-h,fn=gt-h,identity_loss=r['local']-h,detection_loss=gt-r['local'])
