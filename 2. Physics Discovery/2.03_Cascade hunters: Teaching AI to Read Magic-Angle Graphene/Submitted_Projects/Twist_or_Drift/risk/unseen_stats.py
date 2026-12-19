"""Matched tests of three fixed predictors. No imports from the CUDA runtime."""
from pathlib import Path
import numpy as np
from stats import auc
import argparse,hashlib,json

BITS=(np.arange(8)[:,None]>>np.arange(3)[None,:])&1
PARAMETERS=('angle','epsilon','hopping')

def calculate(pred,g,j):
    k=[i for i in range(3) if i!=j]
    out={}
    for bg in range(4):
        name='+'.join(PARAMETERS[axis] for i,axis in enumerate(k) if (bg>>i)&1) or 'stable'
        indexes=(BITS[:,k]==BITS[bg,:2]).all(1)
        assert np.array_equal(BITS[indexes,j],[0,1])
        values=[]
        for key in np.unique(g):
            pair=pred[g==key][:,indexes,j]
            values.append([auc(np.tile([False,True],len(pair)),pair.ravel()),(pair[:,0]>0).mean(),(pair[:,1]>0).mean()])
        m=np.array(values)
        out[name]=dict(zip(('auc','fpr','tpr'),m.mean(0).tolist()),family=m[:,0].tolist())
    grouped=np.array([v['family'] for key,v in out.items()if key!='stable']).mean(0)
    return dict(auc=float(grouped.mean()),by_family=grouped.tolist(),zero_accuracy=float(((pred[...,j]>0)==BITS[:,j]).mean()),by_background=out)

def evaluate(root,lock,verify,old=False):
    d=json.loads((root/'design.json').read_text())
    assert d['lock']==hashlib.sha256(lock.read_bytes()).hexdigest()
    assert d['seed']==(912621 if old else 912680)
    assert d['arms']==(['LMF','HF2'] if old else ['LMF','HF2','HF'])
    assert d['classifiers']==['frozen','mixed','only']
    if old:reference=json.loads((root/'summary.json').read_text())
    with np.load(root/'scores.npz',allow_pickle=False)as t:
        y=t['score'];m=t['material'];extra=t['extra'];src=t['origin']
        r=t['render'];h=t['drift'];rep=t['rep']
    n=len(src)
    assert y.shape==(n,len(d['arms']),3,8,3) and np.isfinite(y).all()
    assert n==6*8*len(d['source']) and np.array_equal(np.unique(src),d['source'])
    assert np.unique(((src*6+rep)*4+h)*2+r).size==n
    coords=np.array(d['labels'])
    assert np.array_equal(coords[src],coords[m[:,0]])
    assert np.all(abs(coords[m]-coords[src][:,None,:])==BITS*[2,20,10])
    assert np.all(np.diff(src.reshape(-1,8),axis=1)==0)
    assert np.all(np.diff(rep.reshape(-1,8),axis=1)==0)
    assert np.all(r.reshape(-1,8)==np.repeat([0,1],4))
    assert np.all(h.reshape(-1,8)==np.tile(np.arange(4),2))
    clean=np.repeat((extra.reshape(-1,2,4,len(d['arms']),8).max((1,3,4))==0)[:,None,:],2,axis=1).ravel()
    family=coords[src,1]*100+coords[src,2]
    answer=dict(seed=912681,draws=20000,sources=len(d['source']),eligible=len(d['eligible']),n=n*8)
    for section,mask in [('all',np.ones(n,bool)),('supported',clean)]:
        geo=answer[section]={}
        for q,view in enumerate(['native','uniform']):
            use=mask&(r==q)
            g=family[use];keys=np.unique(g)
            chosen=np.random.default_rng(912681).integers(len(keys),size=(20000,len(keys)))
            comp=geo[view]=dict(families=keys.tolist(),pairs=int(use.sum()*8))
            for j,name in enumerate(PARAMETERS):
                D=comp[name]={}
                for s,solver in enumerate(d['arms']):
                    tab=D[solver]={}
                    for i,k in enumerate(d['classifiers']):
                        tab[k]=calculate(y[use,s,i],g,j)
                        if old and j==0:
                            ref=reference[section][view][solver][k]
                            assert np.allclose(tab[k]['by_family'],ref['by_family'],rtol=0,atol=1.e-14)
                            assert abs(tab[k]['auc']-ref['auc'])<=1.e-14
                    tab['pooled']=calculate(y[use,s].astype(float).mean(1),g,j)
                    delta=np.array(tab['mixed']['by_family'])-tab['frozen']['by_family']
                    lo,hi=np.percentile(delta[chosen].mean(1),[2.5,97.5])
                    tab['change']=dict(estimate=float(delta.mean()),low=float(lo),high=float(hi))
                D['worst']={k:min(D[f][k]['auc'] for f in d['arms'])for k in [*d['classifiers'],'pooled']}
                D['pooled_better']=D['worst']['pooled']>D['worst']['mixed']
                if view=='native' and section=='all':
                    print(name,[[round(D[f][k]['auc'],5) for k in [*d['classifiers'],'pooled']]for f in d['arms']])
    if old:
        print('PASS all reference angle scores')
        return
    b=answer['all']['native']
    base=b['angle']['HF']
    answer['success']=bool(len(b['families'])>=8 and base['mixed']['auc']>=.85 and base['change']['estimate']>=.05 and base['change']['low']>0)
    file=root/'summary.json'
    if verify: assert json.loads(file.read_text())==answer
    else:file.write_text(json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('lock',type=Path)
    p.add_argument('--verify',action='store_true')
    p.add_argument('--old',action='store_true')
    a=p.parse_args()
    evaluate(a.folder,a.lock,a.verify,a.old)
