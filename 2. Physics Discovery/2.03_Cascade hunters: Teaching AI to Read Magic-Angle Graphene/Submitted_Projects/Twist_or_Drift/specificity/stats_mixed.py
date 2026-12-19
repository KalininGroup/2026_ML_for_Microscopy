"""Recompute the equal-family simultaneous-change comparison from a compact table."""
import argparse,csv,gzip,json
from pathlib import Path
import numpy as np
from stats_origin import auc
NAMES=('untouched','dielectric','ratio','both')
METHODS=('mixed','single','physical')
DRAWS=20_000
SEED=912424

def report(table):
    with gzip.open(table,'rt',newline='') as f:rows=list(csv.DictReader(f))
    x={name:np.asarray([row[name] for row in rows]) for name in rows[0]}
    Y=x['code'].astype(int)
    G=x['family'].astype(int)
    assert np.array_equal(Y,np.arange(len(rows))%8)
    origin=x['source'].astype(int)
    group=x['render'].astype(int)
    clipped=x['outside'].astype(int)>0
    out={}
    for i,tag in enumerate(('native','uniform')):
        use=group==i
        n=use.sum()
        assert np.array_equal(np.bincount(Y[use]),np.full(8,n//8))
        y=Y[use];fam=G[use];unique=np.unique(fam)
        D=dict(n=int(n),outside=int(clipped[use].sum()),groups=unique.tolist(),
               sources=len(np.unique(origin[use])),estimators={})
        for method in METHODS:
            z=x['s_'+method].astype(float)[use]
            p=x['p_'+method].astype(int)[use]
            cut=float(x['c_'+method][0])
            assert np.all(x['c_'+method].astype(float)==cut)
            bits=np.column_stack([x[method+'_flag'+str(j)].astype(int)[use] for j in range(3)])
            reference=(y[:,None]>>np.arange(3)[None,:])&1
            q=dict(exact=float(np.mean(p==y)),confusion=np.bincount(y*8+p,minlength=64).reshape(8,8).tolist(),
                   correct_bits=(bits==reference).mean(0).tolist(),cut=cut,strata={})
            v=[]
            for j,name in enumerate(NAMES):
                ix=(y//2)==j
                truth=(y[ix]%2)==1
                scores=z[ix]
                g=fam[ix]
                t=[]
                for k in unique:
                    t.append(auc(truth[g==k],scores[g==k]))
                def rates(thresh):
                    return dict(tp=int((scores[truth]>thresh).sum()),fp=int((scores[~truth]>thresh).sum()),
                            tpr=float((scores[truth]>thresh).mean()),fpr=float((scores[~truth]>thresh).mean()))
                q['strata'][name]=dict(n=len(truth),family=t,macro=float(np.mean(t)),pooled=auc(truth,scores),
                        zero=rates(0.),fitted=rates(cut))
                v.append(t)
            q['conditional']=np.mean(v[1:],axis=0).tolist()
            q['mean']=float(np.mean(q['conditional']))
            D['estimators'][method]=q
        x1,x2=[D['estimators'][k] for k in ('mixed','single')]
        delta=np.array(x1['conditional'])-np.array(x2['conditional'])
        indices=np.random.default_rng(SEED).integers(len(delta),size=(DRAWS,len(delta)))
        lo,hi=np.quantile(delta[indices].mean(1),[.025,.975])
        D['contrast']=dict(gain=float(delta.mean()),families=len(unique),wins=int((delta>0).sum()),
                             lower=float(lo),upper=float(hi),seed=SEED,draws=DRAWS,
                             criterion=bool(delta.mean()>=.05 and lo>0))
        out[tag]=D
    return out

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    d=report(a.folder/'estimates.csv.gz')
    if a.verify:assert d==json.loads((a.folder/'results.json').read_text())
    print(d['native']['contrast'])
