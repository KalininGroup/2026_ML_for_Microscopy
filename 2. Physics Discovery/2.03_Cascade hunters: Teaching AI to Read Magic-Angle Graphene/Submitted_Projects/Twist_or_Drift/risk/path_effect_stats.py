"""Score signed changes with matched acquisition draws and grouped intervals."""
from pathlib import Path
import numpy as np
from stats import auc
import argparse,hashlib,json
BITS=(np.arange(8)[:,None]>>np.arange(3)[None,:])&1

def score(values,group,keys,cut):
    result={}
    for i,k in enumerate(['stable','epsilon','hopping','both']):
        rates=[]
        for key in keys:
            q=values[group==key,2*i:2*i+2]
            rates.append([(q[:,0]>cut).mean(),(q[:,1]>cut).mean(),auc(np.tile([False,True],len(q)),q.ravel())])
        result[k]=np.array(rates)
    avg=np.mean([result[x]for x in ('epsilon','hopping','both')],axis=0)
    return dict(by_family=avg.tolist(),mean=avg.mean(0).tolist(),backgrounds={k:v.mean(0).tolist()for k,v in result.items()})

def measure(root,verify):
    d=json.loads((root/'design.json').read_text())
    assert d['seed']==912730 and d['arms']==['UA','U0','DA']
    with np.load(root/'scores.npz',allow_pickle=False)as t:
        y=t['score'];m=t['material'];extra=t['extra'];src=t['origin']
        r=t['render'];h=t['drift'];rep=t['rep']
    n=len(src)
    assert y.shape==(n,3,2,8) and np.isfinite(y).all()
    assert n==6*8*len(d['source']) and np.array_equal(np.unique(src),d['source'])
    assert np.unique(((src*6+rep)*4+h)*2+r).size==n
    coords=np.array(d['labels'])
    assert np.array_equal(coords[src],coords[m[:,0]])
    assert np.all(abs(coords[m]-coords[src][:,None,:])==BITS*[2,20,10])
    assert np.all(np.diff(src.reshape(-1,8),axis=1)==0)
    assert np.all(np.diff(rep.reshape(-1,8),axis=1)==0)
    assert np.all(r.reshape(-1,8)==np.repeat([0,1],4))
    assert np.all(h.reshape(-1,8)==np.tile(np.arange(4),2))
    clean=np.repeat((extra.reshape(-1,2,4,3,8).max((1,3,4))==0)[:,None,:],2,axis=1).ravel()
    family=coords[src,1]*100+coords[src,2]
    answer=dict(seed=912731,draws=20000,sources=len(d['source']),eligible=len(d['eligible']),n=n*8*3,
                metric_order=['fpr','tpr','auc'])
    for section,mask in [('all',np.ones(n,bool)),('supported',clean)]:
        geo=answer[section]={}
        for q,view in enumerate(['native','uniform']):
            use=mask&(r==q)
            g=family[use];keys=np.unique(g)
            chosen=np.random.default_rng(912731).integers(len(keys),size=(20000,len(keys)))
            comp=geo[view]=dict(families=keys.tolist(),pairs=int(use.sum()*8))
            for tag,k,cut in [('original',0,0.),('mixed',1,0.),('safer',0,d['thresholds']['safer'])]:
                tab=comp[tag]={f:score(y[use,i,k],g,keys,cut)for i,f in enumerate(d['arms'])}
                delta=np.array(tab['DA']['by_family'])-np.array(tab['U0']['by_family'])
                lo,hi=np.percentile(delta[chosen].mean(1),[2.5,97.5],axis=0)
                tab['change']=dict(estimate=delta.mean(0).tolist(),low=lo.tolist(),high=hi.tolist())
                if section=='all' and view=='native':
                    print(tag,[[round(v,5)for v in tab[f]['mean']]for f in d['arms']],tab['change'])
    b=answer['all']['native']
    base=b['original']['change']
    assert len(b['families'])==11
    answer['success']=base['estimate'][0]>=.05 and base['low'][0]>0
    file=root/'summary.json'
    if verify: assert json.loads(file.read_text())==answer
    else:file.write_text(json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    measure(a.folder,a.verify)
