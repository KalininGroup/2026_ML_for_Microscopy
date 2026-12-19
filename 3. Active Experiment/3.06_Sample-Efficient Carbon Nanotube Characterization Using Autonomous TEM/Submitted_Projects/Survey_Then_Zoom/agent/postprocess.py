"""Image-only per-frame duplicate merging; input dicts are never mutated."""
import numpy as np

def dedupe(dets, dx_m) -> list[dict]:
    if not np.isfinite(dx_m) or dx_m<=0:raise ValueError('dx_m must be positive')
    ds=[dict(d) for d in dets]; parent=list(range(len(ds)))
    def root(i):
        while parent[i]!=i:parent[i]=parent[parent[i]];i=parent[i]
        return i
    for i,g in enumerate(ds):
        a,b=np.array(g['p0'],float),np.array(g['p1'],float);u=b-a;ll=np.linalg.norm(u)
        if ll<=0:continue
        u/=ll
        for j,h in enumerate(ds[:i]):
            aa,bb=np.array(h['p0'],float),np.array(h['p1'],float);v=bb-aa;lh=np.linalg.norm(v)
            if lh<=0:continue
            v/=lh
            if abs(u@v)<np.cos(np.deg2rad(15)):continue
            diameter=min(g['outer_nm'],h['outer_nm']); tol=max(2.,.10*diameter/(dx_m*1e9))
            delta=(aa+bb-a-b)/2
            perp=abs(u[0]*delta[1]-u[1]*delta[0])
            interval=sorted([float((aa-a)@u),float((bb-a)@u)])
            overlap=min(ll,interval[1])-max(0.,interval[0])
            size_ok=abs(g['outer_nm']-h['outer_nm'])<=max(.5,.2*diameter)
            if size_ok and perp<=tol and overlap>.2*min(ll,lh):parent[root(i)]=root(j)
    groups={}
    for i,g in enumerate(ds):groups.setdefault(root(i),[]).append(g)
    out=[]
    for members in groups.values():
        best=max(members,key=lambda d:d.get('confidence',0)*np.sqrt(d.get('length_px',1)))
        g=dict(best)
        if len(members)>1:
            weights=np.array([max(d.get('confidence',0),.05) for d in members])
            g['outer_nm']=float(np.average([d['outer_nm'] for d in members],weights=weights))
            g['n_profiles']=int(sum(d.get('n_profiles',0) for d in members))
        g['merged_count']=len(members);out.append(g)
    return out
