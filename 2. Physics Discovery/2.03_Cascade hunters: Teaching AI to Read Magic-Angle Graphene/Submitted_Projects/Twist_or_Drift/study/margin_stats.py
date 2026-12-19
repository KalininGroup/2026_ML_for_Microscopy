"""Rank and selective angle risk by physical sample, with a clustered resampling check."""
from pathlib import Path
import numpy as np
import argparse,json
NAMES=('margin','loss','survey_distance','position')

def half(r):
    # Retain exactly half of each map in expectation including fractional ties.
    q=np.sort(r,axis=-1)[...,7,None]
    lt=(r<q)
    eq=(r==q)
    w=lt+eq*((8-lt.sum(-1,keepdims=True))/eq.sum(-1,keepdims=True))
    assert np.allclose(w.sum(-1),8.) and np.all(w>=0) and np.all(w<=1)
    return w

def one(data,truth,cond):
    m=np.rint(truth[:,0]*1e3).astype(int)
    P=np.rint(cond[:,0]*1e3).astype(int)
    pick=P[np.argmin(data,-1)]
    loss=np.maximum(1e-12,data.min(-1))
    other=np.maximum(1e-12,np.where(pick[...,None]==P,np.inf,data).min(-1))
    assert np.all(other>=loss)
    diff=np.abs(pick[:,1:]-pick[:,0:1])
    err=abs(pick-m[:,None])
    miss=(err[:,1:]>20).astype(float)
    geometry=miss[:48].mean(0)
    z=np.stack([np.log(loss[:,1:]/other[:,1:]),loss[:,1:],diff,np.broadcast_to(geometry,miss.shape)],axis=1)
    assert np.isfinite(z).all()
    # Check with a literal cross-class enumeration in every map.
    weight=half(z)
    errors=(weight*miss[:,None,:]).sum(2)/8.
    A=np.full((144,len(NAMES)),np.nan)
    for i,b in enumerate(miss.astype(bool)):
        if not (b.any() and (~b).any()):continue
        for k,r in enumerate(z[i]):
            D=r[b][:,None]-r[~b][None,:]
            A[i,k]=((D>0)+.5*(D==0)).mean()
    rng=np.random.default_rng(912568)
    f=np.c_[rng.integers(0,12,size=(20000,12)),rng.integers(12,24,size=(20000,12))]
    test=A[48:].reshape(24,4,4)
    ng=np.isfinite(test[:,:,0]).any(1).reshape(2,12).sum(1)
    counts=np.isfinite(test[:,:,0]).sum(1)
    denom=counts[f].sum(1)
    assert denom.min()>0
    sim=np.nansum(test,axis=1)[f].sum(1)/denom[:,None]
    avg=np.nanmean(A[48:],axis=0)
    delta=sim[:,0]-sim[:,1]
    sub=errors[48:].reshape(24,4,4).mean(1)
    cost=sub[f].mean(1)
    def interval(x):return np.percentile(x,[2.5,97.5]).tolist()
    def subset(block):
        a=A[block];failure=miss[block].sum(1)
        assert np.isfinite(a[:,0]).any()
        return dict(n=len(a),survey_misses=int((err[block,0]>20).sum()),tile_misses=int(failure.sum()),
          all_hit=int((failure==0).sum()),all_miss=int((failure==16).sum()),mixed=int(np.isfinite(a[:,0]).sum()),
          at_least_15=int((failure>=15).sum()),at_least_13_far=int(((diff[block]>=40).sum(1)>=13).sum()),
          positions=miss[block].mean(0).tolist(),worst=int(failure.max()),histogram=np.bincount(failure.astype(int),minlength=17).tolist(),
          auc=dict(zip(NAMES,np.nanmean(a,axis=0).tolist())),selective=dict(zip(NAMES,errors[block].mean(0).tolist())))
    lohi=interval(delta)
    return dict(eligible_families=ng.tolist(),gain=float(avg[0]-avg[1]),interval=lohi,seed=912568,
       passes=bool(min(ng)>=8 and avg[0]>=.75 and avg[0]-avg[1]>=.05 and lohi[0]>0),
       first=subset(slice(0,48)),A=subset(slice(48,96)),B=subset(slice(96,144)),both=subset(slice(48,144)),
       auc_ci={k:interval(sim[:,j]) for j,k in enumerate(NAMES)},selective_ci={k:interval(cost[:,j]) for j,k in enumerate(NAMES)})

def summarize(root,verify):
    config=json.loads((root/'design.json').read_text())
    out=dict(checks=sum(q['checks'] for q in config['panels']),max_error=max(q['max_error'] for q in config['panels']))
    assert out['checks']==4896 and out['max_error']<1e-9
    for mode in ('profiled','known'):
        losses=np.concatenate([np.load(root/q['name'],allow_pickle=False)[mode] for q in config['panels']],axis=1)
        assert losses.shape==(144,17,86)
        out[mode]=one(losses,np.array(config['target']),np.array(config['materials']))
        q=out[mode]
        print(mode,q['passes'],q['gain'],q['interval'],q['both']['auc'],q['both']['selective'],flush=True)
    file=root/'summary.json'
    if verify:assert json.loads(file.read_text())==out
    else:file.write_text(json.dumps(out,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    summarize(a.folder,a.verify)
