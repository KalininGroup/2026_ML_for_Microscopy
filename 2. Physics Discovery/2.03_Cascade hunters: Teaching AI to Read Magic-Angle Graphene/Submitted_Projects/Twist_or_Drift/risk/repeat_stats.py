"""Policy costs and repeat outcomes on held-out acquisition draws only."""
import argparse,json
from pathlib import Path
import numpy as np
from calibrate import sha

def load(folder):
    source=json.loads((folder/'design.json').read_text())
    weights=json.loads((folder.parent/'locked.json').read_text())
    assert sha(folder.parent/'locked.json')==source['lock']
    labels=np.array(source['labels'])
    outside=[];out=[]
    for j in range(8):
        f=folder/f'trial{j}.npz'
        a=json.loads(f.with_suffix('.json').read_text())
        assert a['sha256']==sha(f) and a['permutation']<.0003
        with np.load(f,allow_pickle=False) as t:
            scores=t['scores'];excess=t['outside'];truth=t['targets']
        assert scores.shape==(96,3,4,8) and np.isfinite(scores).all() and (excess>=0).all()
        delta=abs(labels[truth]-labels[:,None,:])
        bits=(np.arange(8)[:,None]>>np.arange(3)[None,:])&1
        assert np.all(delta==bits*[20,200,100])
        assert (excess[:,0]==excess[:,2]).all()
        outside.append(np.any(excess>0,axis=(1,3)))
        out.append(scores)
    # replicate by source by drift by code
    initial,fresh,noise=np.stack(out).transpose(2,0,1,3,4)
    trigger=abs(initial)<=weights['trigger']
    score=lambda v:np.where(trigger,(initial+v)/2,initial)
    c=weights['cut']
    flags=dict(previous=initial>weights['single'],single=initial>c,all=(initial+fresh)*.5>c,
               selective=score(fresh)>c,noise=score(noise)>c)
    assert np.array_equal(flags['selective'][~trigger],flags['previous'][~trigger])
    assert np.array_equal(flags['selective'][trigger],flags['all'][trigger])
    families=np.unique(labels[:,1:],axis=0,return_inverse=True)[1]
    return flags,trigger,np.stack(outside),labels,families

BACKGROUNDS=['neither','epsilon','hopping','both']
def summarize(folder,verify):
    f,t,bad,L,G=load(folder)
    idx=np.argsort(G,kind='stable')
    codes=np.array([[g*2,g*2+1] for g in range(4)])
    assert np.all(np.bincount(G)==4)
    fam=idx.reshape(-1,4)
    A=np.where(fam[:,0]<48)[0];B=np.where(fam[:,0]>=48)[0]
    assert len(A)==len(B)==12
    rng=np.random.default_rng(912483)
    boot=np.hstack([rng.choice(x,size=(20000,12)) for x in (A,B)])
    def avg(vec,ci=False):
        assert np.isfinite(vec).all()
        out=dict(mean=float(vec.mean()),A=float(vec[A].mean()),B=float(vec[B].mean()))
        if ci:
            lo,hi=np.percentile(vec[boot].mean(1),[2.5,97.5])
            out.update(low=float(lo),high=float(hi))
        return out
    def panel(mask,ci):
        n=mask.sum((0,2))
        assert np.min(n)>0,'A whole source has no observations'
        def vec(z):
            rates=(z*mask[:,:,:,None]).sum((0,2))/n[:,None]
            return rates[fam].mean(1)
        shares=vec(t)
        rates={k:vec(z) for k,z in f.items()}
        result=dict(used=int(mask.sum()),cost=avg(shares.mean(1),ci),policies={})
        for name,r in rates.items():
            summary={}
            for g,(neg,pos) in zip(BACKGROUNDS,codes):
                summary[g]=dict(fpr=avg(r[:,neg],ci),tpr=avg(r[:,pos],ci),repeat=avg(shares[:,[neg,pos]].mean(1),False))
            summary['worst']={'fpr':float(r.mean(0)[2::2].max()),'tpr':float(r.mean(0)[3::2].min())}
            summary['mean_tpr']=avg(r[:,3::2].mean(1),ci)
            result['policies'][name]=summary
        result['gain']={k:avg((rates['selective']-z)[:,3::2].mean(1),ci) for k,z in rates.items() if k!='selective'}
        return result
    main=panel(np.ones_like(bad,dtype=bool),True)
    stress=panel(~bad,True)
    drift=[panel(np.broadcast_to((np.arange(4)==j)[None,None,:],bad.shape),False) for j in range(4)]
    entry=main['policies']['selective']['worst']
    passed=bool(entry['tpr']>=.80 and entry['fpr']<=.05 and main['cost']['mean']<=.4 and main['gain']['previous']['low']>0)
    secondary=all(d['policies']['selective']['worst']['fpr']<=.05 and d['policies']['selective']['worst']['tpr']>=.75 for d in drift)
    info=dict(case_count=t.size,extra_pairs=int(t.sum()),primary=main,stress=stress,drift=drift,passed=passed,secondary=secondary,
              inference_draws=20000,seed=912483)
    dst=folder/'summary.json'
    if verify:assert json.loads(dst.read_text())==info
    else:dst.write_text(json.dumps(info,sort_keys=True,allow_nan=False,indent=2)+'\n')
    print('repeat policy',passed,secondary,entry,main['cost'],main['gain']['previous'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    summarize(a.folder,a.verify)
