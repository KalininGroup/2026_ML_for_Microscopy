"""Reproduce solver continuation statistics from per-material distances."""
import numpy as np, math,json,argparse
from pathlib import Path
KEYS=['primary','raw','blur3','f_only']
def summary(x):
    x=np.array(x,float)
    if not len(x):return None
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),p95=float(np.quantile(x,.95)),maximum=float(x.max()))
def aggregate(q,column,cut,threshold,uncertainty=False):
    arr=q[column]
    valid=np.isfinite(arr[:,0])
    assert np.array_equal(valid,np.isfinite(arr[:,1]))
    keep=valid.sum(1)>=cut
    if not keep.any():return None
    D=arr[keep];n=valid[keep].sum(1)
    rate=(D>threshold).sum(2)/n[:,None]
    avg=np.nansum(D,axis=2)/n[:,None]
    by_family=q['labels'][keep,1:]
    groups=np.unique(by_family,axis=0)
    family=np.stack([rate[(by_family==k).all(1)].mean(0) for k in groups])
    diff=family[:,0]-family[:,1]
    result=dict(materials=int(keep.sum()),rows=int(n.sum()),families=groups.tolist(),
        threshold=threshold,by_family=family.tolist(),mean_fraction=family.mean(0).tolist(),
        advantage=float(diff.mean()),wins=int((diff>0).sum()),ties=int((diff==0).sum()),
        mean_tv=np.mean([avg[(by_family==k).all(1)].mean(0) for k in groups],axis=0).tolist(),
        distribution=[summary(v[np.isfinite(v)]) for v in D.transpose(1,0,2)])
    if uncertainty:
        rng=np.random.Generator(np.random.PCG64(17182214))
        b=diff[rng.integers(len(diff),size=(20000,len(diff)))].mean(1)
        lo,hi=np.quantile(b,[.025,.975])
        result.update(interval=[float(lo),float(hi)],passed=bool(diff.mean()>=.02 and lo>0),
           by_row=[dict(n=int(len(v)),rates=(v>threshold).mean(0).tolist(),means=v.mean(0).tolist(),
                        counts=(v>threshold).sum(0).tolist()) if len(v) else None for v in
                   [D[valid[keep,j],:,j] for j in range(36)]])
    return result
def analyze(f,verify):
    with np.load(f/'distances.npz',allow_pickle=False) as q:
        assert len(q['labels'])==86
        assert np.unique(q['labels'],axis=0).shape==(86,3)
        response={'pairs':['D-U','U0-U'],'fields':KEYS,'frequency':{}}
        for col in KEYS:
            response['frequency'][col]=aggregate(q,col,28,.05,col=='primary')
        response['sensitivity']={k:aggregate(q,'primary',c,t) for k,c,t in [('at_least_one',1,.05),('smaller',28,.025),('larger',28,.10)]}
        for tag in ['nf','mu']:
            response[tag]=[summary(abs(x[np.isfinite(x)])) for x in q[tag].transpose(1,0,2)]
        control=[]
        for name,ctrl in zip(q['anchor_labels'],q['control']):
            j=np.isfinite(ctrl[0])
            assert np.all(np.isfinite(ctrl)==j[None,:])
            if not j.any():
                control.append(dict(coordinate=name.tolist(),n=0));continue
            u=ctrl[:,j]
            control.append(dict(coordinate=name.tolist(),n=int(j.sum()),
                            averages=u.mean(1).tolist(),across_direction=float(u[:2].mean()),across_stream=float(u[2:].mean()),
                            frequency=(u>.05).mean(1).tolist()))
        response['control']=control
        response['control_order']=['DA-UA','DB-UB','UA-UB','DA-DB']
        response['qmc_fields']=['UA','DA','UB','DB']
        response['qmc']=[summary(v[np.isfinite(v)]) for v in q['qmc']]
        primary=response['frequency']['primary']
        assert primary is not None
        print('directional change >0.05, U0 change >0.05',primary['mean_fraction'],'delta',primary['advantage'],
              primary['interval'],primary['passed'],flush=True)
    path=f/'summary.json'
    if verify:assert json.loads(path.read_text())==response
    else:path.write_text(json.dumps(response,sort_keys=True,indent=2,allow_nan=False)+'\n')
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    analyze(a.folder,a.verify)
