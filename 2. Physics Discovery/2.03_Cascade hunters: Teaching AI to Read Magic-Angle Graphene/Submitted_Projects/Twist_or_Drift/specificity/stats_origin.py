"""Recompute the two primary results from compact per-pair score tables on CPU."""
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
import csv, json, argparse, gzip
from collections import defaultdict

DRAWS=20000
FAMILY_SEED=912404
CONTRASTS=dict(all=[0,2,3],stable=[0],other=[2,3],dielectric=[2],ratio=[3])
FIELDS=('bias33','both33')
SUPPORTS=('native','uniform')
HISTORICAL=0.09528939425945282

def auc(truth,score):
    y=np.asarray(truth,bool)
    m=int(y.sum());n=len(y)-m
    assert min(n,m)>0 and np.isfinite(score).all()
    return float((rankdata(score)[y].sum()-m*(m+1)/2)/(n*m))

def cut(label,score):
    q=np.sort(score[label!=1])
    i=(len(q)*5)//100
    tau=float(q[len(q)-1-i])
    assert (q>tau).sum()<=i
    return tau

def metrics(y,score,method,flags,threshold,family,pred=None):
    families=np.unique(family)
    assert np.array_equal(np.unique(y),np.arange(4))
    control=method=='registered' and flags[0]=='bias33'
    pool={};group={}
    for name,neg in CONTRASTS.items():
        mask=(y==1)|np.isin(y,neg)
        pool[name]=auc(y[mask]==1,score[mask])
        temp=[]
        for f in families:
            ix=mask&(family==f)
            temp.append(auc(y[ix]==1,score[ix]))
        group[name]=temp
    macro={k:float(np.mean(z)) for k,z in group.items()}
    def tally(tau):
        counts=[int(np.count_nonzero((y==k)&(score>tau))) for k in range(4)]
        base=np.bincount(y,minlength=4)
        return dict(cut=float(tau),counts=counts,denominator=base.tolist(),
                    tpr=float(counts[1]/base[1]),fpr=float((sum(counts)-counts[1])/(len(y)-base[1])))
    out=dict(estimate=tally(threshold),pooled=pool,macro=macro,families=families.tolist(),group=group)
    if control:out['previous']=tally(HISTORICAL)
    if pred is not None:
        C=np.bincount(y*4+pred,minlength=16).reshape(4,4)
        out['confusion']=C.tolist()
        out['accuracy']=float(np.trace(C)/C.sum())
    return out

def bootstrap(a,b,minimum):
    d=np.array(a)-np.array(b)
    rng=np.random.default_rng(FAMILY_SEED)
    dist=d[rng.integers(len(d),size=(DRAWS,len(d)))].mean(axis=1)
    lo,hi=np.quantile(dist,[.0125,.9875])
    return dict(first=float(np.mean(a)),second=float(np.mean(b)),delta=float(d.mean()),
                lower=float(lo),upper=float(hi),n=len(d),wins=int((d>0).sum()),margin=minimum,
                meets=bool(d.mean()>=minimum and lo>0))

def inspect(rows):
    assert len(rows)>0
    cols=list(rows[0])
    x={k:np.asarray([row[k] for row in rows]) for k in cols}
    field=str(x['field'][0])
    assert ((x['field']==field).all() and field in FIELDS)
    methods=[c[2:] for c in cols if c.startswith('s_')]
    y=x['change'].astype(int)
    family=x['eps10'].astype(int)*100+x['ratio100'].astype(int)
    assert np.array_equal(y,np.arange(len(y))%4)
    output={}
    for i,tag in enumerate(SUPPORTS):
        ix=x['render'].astype(int)==i
        n=ix.sum()
        assert np.array_equal(np.bincount(y[ix]),np.full(4,n//4))
        hh=dict(rows=int(n),outside=int((x['outside'].astype(int)[ix]>0).sum()),
                source_families=len(np.unique(family[ix])),sources=len(np.unique(x['source'][ix])),scores={})
        for method in methods:
            s=x['s_'+method].astype(float)
            pred=x.get('p_'+method)
            if pred is not None:pred=pred.astype(int)[ix]
            thresholds=np.unique(x['t_'+method].astype(float))
            assert len(thresholds)==1
            r=metrics(y[ix],s[ix],method,(field,tag),thresholds[0],family[ix],pred)
            hh['scores'][method]=r
        output[tag]=hh
    return output

def primary(report):
    x=report['bias33']['native']['scores']['registered']['group']
    y=report['both33']['native']['scores']
    assert y['learned']['families']==y['physical']['families']==report['bias33']['native']['scores']['registered']['families']
    return dict(H1=bootstrap(x['stable'],x['other'],.10),
                H2=bootstrap(y['learned']['group']['all'],y['physical']['group']['all'],.05),
                method='Family macro ROC area. Paired 97.5% percentile intervals over source families.',
                seed=FAMILY_SEED,repeats=DRAWS)

def analyze(root):
    combined={}
    for field in FIELDS:
        with gzip.open(root/(field+'.csv.gz'),'rt',newline='') as f:
            combined[field]=inspect(list(csv.DictReader(f)))
    return combined,primary(combined)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    combined,main=analyze(a.folder)
    if a.verify:
        for name,value in [('results',combined),('primary',main)]:
            previous=json.loads((a.folder/(name+'.json')).read_text())
            assert previous==value,name
    print(json.dumps(main,indent=2))
