"""Evaluate the frozen conditional cutoff with joint family uncertainty."""
from pathlib import Path
import math,datetime,json,argparse,hashlib
import numpy as np
from noise_cut import blend,sha
from unseen_stats import BITS

def read(f):return json.loads(f.read_text())

def quantile(raw,g):
    # Independent check of the discrete weighted cut by expanding each family.
    _,inv,counts=np.unique(g,return_inverse=True,return_counts=True)
    total=math.lcm(*map(int,counts))
    samples=np.sort(np.repeat(raw,total//counts[inv]))
    m=(39*len(samples)+39)//40
    return float(samples[m-1])

def verify_policy(base,f):
    rule=read(f/'policy.json')
    assert rule['level']=='39/40' and rule['seed']==912800
    assert rule['calibration']==sha(base/'scores.npz')and rule['design']==sha(base/'design.json')
    assert rule['script']==sha(f/'policy.py')
    with np.load(base/'scores.npz',allow_pickle=False)as v:
        z=v['render']==0
        coord=np.array(read(base/'design.json')['labels'])[v['origin'][z]]
        g=coord[:,1]*100+coord[:,2]
        _,score=blend(v['score'][z],v['logit'][z])
    cut=[max(quantile(score[:,j,k],g)for k in (0,2,4,6))for j in range(3)]
    assert rule['hf2']==cut[1] and rule['rest']==max(cut[0],cut[2])
    return rule

def one(folder,rule,old,tag):
    f=folder/tag
    d=read(f/'design.json')
    assert d['plan']==sha(Path(__file__).with_name('LIMIT.md'))
    assert d['seed']==912830 and d['reps']==24 and d['noise']==tag
    assert d['lock']==rule['source'] and d['arms']==['LMF','HF2','HF']
    assert d['classifiers']==['frozen','mixed','only','triad']
    with np.load(f/'scores.npz',allow_pickle=False)as t:v=dict(t.items())
    src=v['origin'];rep=v['rep'];m=v['material'];h=v['drift'];r=v['render']
    n=len(src)
    assert n==24*8*44 and np.array_equal(np.unique(src),d['source'])
    assert np.unique(((src*24+rep)*4+h)*2+r).size==n
    x=np.array(d['labels'])
    assert np.array_equal(x[src],x[m[:,0]])
    assert np.all(abs(x[m]-x[src][:,None,:])==BITS*[2,20,10])
    assert np.all(h.reshape(-1,8)==np.tile(np.arange(4),2)) and np.all(r.reshape(-1,8)==np.repeat([0,1],4))
    family=x[src,1]*100+x[src,2]
    score=v.pop('score');z=v['logit']
    assert score.shape==(n,3,4,8)and z.shape==(n,3,4,3)and np.isfinite(score).all()and np.isfinite(z).all()
    assert np.array_equal(z,np.repeat(z[::4],4,axis=0))
    p,y=blend(score,z)
    # Compute each decision before any grouping or use of the intervention labels.
    cuts={'primary':np.where(p>=.5,rule['hf2'],rule['rest'])[...,None],
          'previous':np.where(p>=.5,old['hf2'],old['rest'])[...,None],
          'single':2.30,'zero':0.}
    groups=np.unique(family)
    assert len(groups)==12
    rates={}
    for name,c in cuts.items():
        al=(y>c).reshape(n,3,4,2)
        rates[name]=np.array([[al[(family==g)&(r==mode)].mean(0) for g in groups]for mode in (0,1)])
    return rates,v,groups

def interval(values):
    return [float(v)for v in np.percentile(values,[2.5,97.5])]
def evaluate(root,policy,prior,verify):
    rule=verify_policy(root.parent/'binary',policy)
    old=read(prior)
    assert all(read(root/tag/'design.json')['calibrated']==sha(prior)for tag in ('normal','high'))
    raw={}
    for tag in ('normal','high'):
        raw[tag],ctx,keys=one(root,rule,old,tag)
        if tag=='normal':ref=ctx
        else:assert set(ref)==set(ctx)and all(np.array_equal(ref[k],ctx[k])for k in ctx)
    N=20000
    picks=np.random.default_rng(912831).integers(12,size=(N,12))
    count=np.stack([(picks==j).sum(1)for j in range(12)],axis=1)
    report=dict(pairs=int(len(ref['origin'])*3*8*2),families=keys.tolist(),draws=N,seed=912831,
                fields=['LMF','HF2','HF'],contexts=['stable','epsilon','hopping','both'],metrics=['fpr','tpr'],
                policy=sha(policy/'policy.json'),old=sha(prior),source={t:sha(root/t/'scores.npz')for t in raw})
    assert report['pairs']==405504
    for j,key in enumerate(['native','uniform']):
        methods=report[key]={}
        for name in raw['normal']:
            method=methods[name]={}
            total=[]
            for tag in ('normal','high'):
                block=raw[tag][name][j]
                mean=block.mean(0)
                picked=(count@block.reshape(12,-1)/12.).reshape(N,3,4,2)
                total.append(picked)
                lo,hi=np.percentile(picked,[2.5,97.5],axis=0)
                mx,mn=mean[:,:,0].max(),mean[:,:,1].min()
                ok=(mean[:,:,0]<.05)&(mean[:,:,1]>=.50)
                method[tag]=dict(max_fpr=float(mx),min_tpr=float(mn),passed=int(ok.sum()),
                     mean=mean.tolist(),low=lo.tolist(),high=hi.tolist(),
                     rates_by_family=block.tolist(),
                     max_fpr_interval=interval(picked[...,0].max((1,2))),min_tpr_interval=interval(picked[...,1].min((1,2))))
            both=np.stack(total,1)
            method['max_fpr_interval']=interval(both[...,0].max((1,2,3)))
            method['min_tpr_interval']=interval(both[...,1].min((1,2,3)))
            method['passed']=sum(method[k]['passed']for k in raw)
        print(key,[(k,v['passed'],round(max(v[t]['max_fpr']for t in raw),6),round(min(v[t]['min_tpr']for t in raw),6))for k,v in methods.items()])
    report['success']=report['native']['primary']['passed']==24
    report['uniform_guard']=report['uniform']['primary']['passed']==24
    out=root/'summary.json'
    if verify: assert read(out)==report
    else:out.write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','policy','prior'):p.add_argument(k,type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    evaluate(a.root,a.policy,a.prior,a.verify)
