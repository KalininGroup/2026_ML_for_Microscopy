"""Retrospective two-bracket study. Works from calibration vectors, no test archive required."""
import numpy as np,sys,json
from pathlib import Path
src=Path(__file__).parent
rows=json.loads((src/'eligible.json').read_text())
names=sorted({r['series']for r in rows})
groups=np.array([names.index(r['series'])for r in rows])
x=np.array([r['pair']for r in rows]);y=np.array([r['target']for r in rows])
wd=np.abs([r['wd']for r in rows])
mag=np.linalg.norm(y,axis=1)
assert len(rows)==55 and len(names)==22 and min(mag)>0
assert len(set(tuple(r['target'])+(r['wd'],)for r in rows))==len(rows)
x=x/np.linalg.norm(x,axis=1,keepdims=True)
y=y/mag[:,None]
mom=x[:,:,None]*y[:,None,:]
g=np.stack([mom[groups==i].mean(0)for i in range(len(names))])
def fit(z):
    u,s,vt=np.linalg.svd(z)
    return u@vt
maps=fit(mom[:,None,:,:]+mom[None,:,:,:])
orient=np.sign(np.linalg.det(maps))
d=np.abs(y@y.T);angles=np.cos(np.pi/6)
def check(test,omit=-1,mode='primary'):
    ref=fit(g[[i for i in range(len(names))if i not in (test,omit)]].mean(0))
    truth=np.sign(np.linalg.det(ref))
    held=np.einsum('ijab,ab->ij',maps,g[test])
    train=(groups!=test)&(groups!=omit)
    open_pairs=train[:,None]&train[None,:]&(groups[:,None]!=groups[None,:])
    a,b=np.where(open_pairs&(d<=.25))
    matched=open_pairs[a]&(d[a]>angles)
    if mode=='series':matched&=groups[b,None]==groups
    if mode=='wd':matched&=np.abs(wd[b,None]-wd)<=1
    gaps=np.abs(np.log(mag[b,None]/mag))
    gaps[~matched]=np.inf
    c=np.argmin(gaps,axis=1)
    keep=np.min(gaps,axis=1)<=np.log(1.25)
    n=len(keep)
    a,b,c=a[keep],b[keep],c[keep]
    assert len(a)>0
    assert np.all(groups[a]!=test)and np.all(groups[b]!=test)and np.all(groups[c]!=test)
    assert np.all(d[a,c]>angles)and np.all(d[a,b]<=.25)
    anchors,inv,count=np.unique(a,return_inverse=True,return_counts=True)
    wt=1./count[inv]/len(anchors)
    assert abs(wt.sum()-1)<1e-10
    mean=lambda val:float(wt@val)
    free=(held*open_pairs).sum(1)/np.maximum(open_pairs.sum(1),1)
    return dict(candidates=n,matches=len(a),anchors=len(anchors),spread=mean(held[a,b]),tight=mean(held[a,c]),
       free=mean(free[a]),gain=mean(held[a,b]-held[a,c]),negative_spread=mean(held[a,b]<0),negative_tight=mean(held[a,c]<0),
       wrong_spread=mean(orient[a,b]!=truth),wrong_tight=mean(orient[a,c]!=truth),partner_spread=mean(mag[b]),partner_tight=mean(mag[c]),
       abs_wd_spread=mean(wd[b]),abs_wd_tight=mean(wd[c]))
def aggregate(series):
    return {k:float(np.mean([row[k]for row in series]))for k in series[0]}
def compute():
    out={}
    for mode in ('primary','series','wd'):
        info={s:check(i,mode=mode)for i,s in enumerate(names)}
        out[mode]=dict(means=aggregate(list(info.values())),series=info)
    los={name:aggregate([check(i,j)for i in range(len(names))if i!=j])['gain']for j,name in enumerate(names)}
    out['drop_series']=los
    wins=sum(r['gain']>0 for r in out['primary']['series'].values())
    m=out['primary']['means']
    out['positive_series']=wins
    out['criteria_met']=bool(m['gain']>=.03 and wins>11 and m['spread']>m['free'] and min(los.values())>=.03)
    one=[i for i in range(len(names))if np.min(d[groups==i][:,groups==i])<=angles]
    a=[]
    for i in one:
        for j in range(len(names)):
            if i==j:continue
            base=fit(np.delete(g,j,axis=0).mean(0))
            value=np.sum(fit(g[i])*g[j])
            a.append([value,np.sum(base*g[j])-value])
    out['single_series']=dict(eligible=len(one),evaluations=len(a),negative=int((np.array(a)[:,0]<0).sum()),median_shortfall=float(np.median(np.array(a)[:,1])))
    return out
if __name__=='__main__':print(json.dumps(compute(),indent=2))

