"""Audit the three-way survey selector."""
from pathlib import Path
import numpy as np
from unseen_stats import calculate,BITS
import argparse,hashlib,json

def evaluate(root,verify):
    d=json.loads((root/'design.json').read_text())
    assert d['plan']==hashlib.sha256(Path(__file__).with_name('BINARY.md').read_bytes()).hexdigest()
    assert d['lock']==hashlib.sha256((root.parent/'specialists/frozen.json').read_bytes()).hexdigest()
    assert d['arms']==['LMF','HF2','HF'] and d['classifiers']==['frozen','mixed','only','triad']
    assert d['seed']==912800 and d['reps']==6
    with np.load(root/'scores.npz',allow_pickle=False)as t:
        y=t['score'];m=t['material'];extra=t['extra'];src=t['origin']
        r=t['render'];h=t['drift'];rep=t['rep'];logit=t['logit']
    n=len(src)
    assert y.shape==(n,3,4,8) and np.isfinite(y).all()
    assert n==6*8*len(d['source']) and np.array_equal(np.unique(src),d['source'])
    assert np.unique(((src*6+rep)*4+h)*2+r).size==n
    assert logit.shape==(n,3,4,3) and np.isfinite(logit).all()
    assert np.array_equal(logit,np.repeat(logit[::4],4,axis=0))
    z=logit.mean(2)
    u=np.exp(z-z.max(2,keepdims=True))
    weights=u/u.sum(2,keepdims=True)
    choice=(weights[...,None]*y[:,:,1:]).sum(axis=2)
    coords=np.array(d['labels'])
    assert np.array_equal(coords[src],coords[m[:,0]])
    assert np.all(abs(coords[m]-coords[src][:,None,:])==BITS*[2,20,10])
    assert np.all(np.diff(src.reshape(-1,8),axis=1)==0) and np.all(np.diff(rep.reshape(-1,8),axis=1)==0)
    assert np.all(r.reshape(-1,8)==np.repeat([0,1],4)) and np.all(h.reshape(-1,8)==np.tile(np.arange(4),2))
    clean=np.repeat((extra.reshape(-1,2,4,3,8).max((1,3,4))==0)[:,None,:],2,axis=1).ravel()
    family=coords[src,1]*100+coords[src,2]
    answer=dict(seed=912801,draws=20000,pairs=n*8*3)
    for section,mask in [('all',np.ones(n,bool)),('supported',clean)]:
        geo=answer[section]={}
        for q,view in enumerate(['native','uniform']):
            use=mask&(r==q)
            g=family[use];keys=np.unique(g)
            chosen=np.random.default_rng(912801).integers(len(keys),size=(20000,len(keys)))
            comp=geo[view]=dict(families=keys.tolist(),pairs=int(use.sum()*8))
            tmp={k:y[use,:,j] for j,k in enumerate(d['classifiers'])}
            tmp['pooled']=y[use,:,:3].mean(2)
            tmp['pooled4']=y[use].mean(2)
            tmp['previous']=choice[use]
            tmp['paired']=y[use,:,2:].mean(2)
            p=weights[use,:,1,None]
            tmp['chosen']=p*y[use,:,2]+(1-p)*y[use,:,3]
            comp['agreement']={arm:float((weights[use,j].argmax(1)==j).mean())for j,arm in enumerate(d['arms'])}
            comp['distinct_surveys']=int(len(np.unique(src[use]*6+rep[use])))
            draws={}
            for k,score in tmp.items():
                table=comp[k]={}
                for s,f in enumerate(d['arms']):table[f]=calculate(score[:,s,:,None],g,0)
                val=np.array([table[f]['by_family']for f in d['arms']])
                table['minimum']=float(val.mean(1).min())
                table['mean']=float(val.mean())
                draws[k]=val[:,chosen].mean(2).min(0)
            for k in ('pooled4','triad','paired','previous'):
                a,b=np.quantile(draws['chosen']-draws[k],[.025,.975])
                comp['vs_'+k]=dict(estimate=comp['chosen']['minimum']-comp[k]['minimum'],low=float(a),high=float(b))
            comp['guard']=all(comp['chosen'][f]['auc']>=comp['pooled4'][f]['auc']-.03 for f in d['arms'])
    b=answer['all']['native']
    answer['success']=b['guard'] and b['chosen']['minimum']>=.91 and b['vs_pooled4']['estimate']>=.025 and b['vs_pooled4']['low']>0
    file=root/'summary.json'
    if verify: assert json.loads(file.read_text())==answer
    else:file.write_text(json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n')
    print(answer['success'],b['vs_pooled4'],b['guard'],{k:round(b[k]['minimum'],5)for k in tmp})
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    evaluate(a.folder,a.verify)
