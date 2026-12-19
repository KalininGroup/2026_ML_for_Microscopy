"""Audit shuffled order, identical input, individual hashes and matched nuisances."""
from worlds import (np, Path, argparse, json, digest, save, draw, Library, TheoryCascade)
from predict import neural
import os
from types import SimpleNamespace


def hashes(root,fov):
    counts={}
    seen=set()
    for stage,n in (('train',128),('dev',2),('test',4)):
        items=set()
        total=0
        for i in range(n):
            p=root/stage/('fov%d'%fov)/('r%03d.npy'%i)
            assert digest(p.read_bytes())==json.loads(p.with_suffix('.json').read_text())['sha256']
            a=np.load(p,mmap_mode='r',allow_pickle=False)
            for x in a:items.add(digest(x.tobytes()))
            total+=len(a)
        assert not seen.intersection(items)
        seen.update(items)
        counts[stage]=dict(rows=total,distinct=len(items))
    return counts


def audit(a,fov):
    row_counts=hashes(a.root,fov)
    cfg=SimpleNamespace(fov=fov,models=a.models,method='randomized',device=os.getenv("SHORTCUT_DEVICE",str(fov)))
    model,token=neural(cfg)
    rng=np.random.default_rng(74689+fov)
    lib=Library()
    labels=lib.labels()
    verify={}
    for stage,n in (('dev',2),('test',4)):
        diff=0.;flips=0;bad=0;total=0
        for rep in range(n):
            stem='r%03d'%rep
            p=a.root/stage/('fov%d'%fov)/(stem+'.npy')
            X=np.load(p,allow_pickle=False)
            ids=rng.permutation(len(X))
            shuf=model(X[ids])
            fixed=shuf[:,np.argsort(ids)]
            with np.load(a.pred/stage/('fov%d'%fov)/(stem+'_randomized.npz'),allow_pickle=False) as rec:
                assert str(rec['method'])==token and str(rec['input_sha'])==digest(p.read_bytes())
                ref=rec['logits']
            diff=max(diff,float(np.abs(ref-fixed).max()))
            flips+=int(np.sum(ref.astype(float).mean(0).argmax(1)!=fixed.astype(float).mean(0).argmax(1)))
            y=np.array([r[0] for r in json.loads(p.with_suffix('.json').read_text())['jobs']])
            bad+=int(np.sum(shuf.astype(float).mean(0).argmax(1)==y))
            total+=len(y)
        verify[stage]=dict(max_logit_change=diff,flipped_predictions=flips,n=total,misaligned_correct=bad)
    results={}
    for tag in ('nearest','linear','common','smooth','outer'):
        pred=[];extent=[];negative=[]
        for rep in range(4):
            maps=[]
            for k in range(len(lib)):
                cas=lib.cascade(k)
                if tag in ('common','smooth','outer'):
                    nu=np.linspace(-3.2,3.2,65)
                    assert nu[0]>=cas.nu[0] and nu[-1]<=cas.nu[-1]
                    j=np.clip(np.searchsorted(cas.nu,nu),1,len(cas.nu)-1)
                    t=((nu-cas.nu[j-1])/(cas.nu[j]-cas.nu[j-1]))[:,None]
                    def regrid(X):return X[j-1]*(1.-t)+X[j]*t
                    cas=TheoryCascade(cas.w,nu,regrid(cas.Af),regrid(cas.Ac),{})
                mode='nearest' if tag=='nearest' else 'linear'
                arm=tag if tag in ('smooth','outer') else 'unaltered'
                x,ext=draw(cas,fov,65001+rep,rep,'test',arm,mode)
                maps.append(x)
                extent.append(ext[0]>0)
            X=np.stack(maps)
            if tag=='nearest' and rep==0:
                same=model(np.repeat(X[:1],len(X),axis=0)).astype(float).mean(0).argmax(1)
                assert len(set(same))==1 and sum(same==np.arange(len(lib)))==1
            q=rng.permutation(len(X))
            y=model(X[q]).astype(float).mean(0).argmax(1)
            pred.extend(y[np.argsort(q)])
            negative.extend(y)
        y=np.tile(np.arange(len(lib)),4)
        delta=np.abs(labels[pred,0]-labels[y,0])
        results[tag]=dict(n=len(y),exact=int(np.sum(y==pred)),misaligned_correct=int(np.sum(y==negative)),
                          clipped=int(sum(extent)),mae=float(delta.mean()),fail=int(sum(delta>.03+1e-10)))
        print(fov,tag,results[tag],flush=True)
    report=dict(counts=row_counts,hash_intersection=0,fov=fov,model=token,permutation=verify,
                identical_correct=1,identical_n=86,matched=results)
    save(a.out/('audit_fov%d.json'%fov),report)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for name in ('root','pred','models','out'):p.add_argument('--'+name,type=Path,required=True)
    a=p.parse_args()
    a.out.mkdir(exist_ok=True,parents=True)
    for fov in (0,3):audit(a,fov)
