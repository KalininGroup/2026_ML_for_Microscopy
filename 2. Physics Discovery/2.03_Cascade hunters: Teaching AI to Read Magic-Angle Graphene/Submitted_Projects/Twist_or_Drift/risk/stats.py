"""Recalculate the joint stress test with equal family mass and paired draws."""
from pathlib import Path
import argparse, json, hashlib, sys
import numpy as np
from scipy.stats import rankdata

def auc(y,z):
    m=y.sum()
    n=len(z)-m
    assert min(n,m)>0 and np.isfinite(z).all()
    return float((rankdata(z)[y].sum()-m*(m+1)/2)/(n*m))

BG=('stable','epsilon','hopping','both')
N=20000

def compute(d,cuts):
    catalogues=np.unique(d['catalogue'])
    assert len(catalogues)==2
    families=[np.unique(d['family'][d['catalogue']==k]) for k in catalogues]
    all_f=np.concatenate(families)
    assert len(np.unique(all_f))==len(all_f)
    rng=np.random.default_rng(912437)
    order=np.column_stack([rng.integers(len(ff),size=(N,len(ff)))+i for ff,i in
                          zip(families,[0,len(families[0])])])
    def details(x,ci):
        result={'mean':float(x.mean()),'A':float(x[:len(families[0])].mean()),
                'B':float(x[len(families[0]):].mean())}
        if ci:
            lo,hi=np.percentile(x[order].mean(1),[2.5,97.5])
            result.update(lower=float(lo),upper=float(hi),by_family=x.tolist())
        return result
    def panel(t,ci):
        sm={}
        for g,name in enumerate(BG):
            ds=t[t['code']//2==g]
            yy=ds['code']%2==1
            by_f=[ds['family']==f for f in all_f]
            assert all(y.sum()==len(y)//2 for y in (yy[b] for b in by_f))
            score=ds['score']
            metrics=dict(auc=details(np.array([auc(yy[b],score[b]) for b in by_f]),ci))
            for lab,cut in cuts.items():
                flags=score>cut
                metrics[lab]={}
                for key,truth in (('fpr',~yy),('tpr',yy)):
                    x=np.array([flags[truth&b].mean() for b in by_f])
                    metrics[lab][key]=details(x,ci)
                    metrics[lab][key].update(calls=int(flags[truth].sum()),total=int(truth.sum()))
            dif=np.array([(score>cuts['safer']).astype(float)-(score>cuts['legacy']).astype(float)])[0]
            for key,truth in (('delta_fpr',~yy),('delta_tpr',yy)):
                metrics[key]=details(np.array([dif[truth&b].mean() for b in by_f]),ci)
            sm[name]=metrics
        return sm
    info=dict(n=len(d),sources=len(np.unique(d['source'])),families=all_f.astype(int).tolist(),
              draws=N,seed=912437,definitions='Equal source family mass. Resample within A and B.',
              outside_pairs=int((d['outside']>0).sum()))
    for r,k in enumerate(('native','uniform')):
        t=d[d['render']==r]
        p=panel(t,True)
        info[k]=p
        info[k+'_drift']=[panel(t[t['drift']==i],False) for i in range(4)]
        info[k+'_limits']={name:dict(worst_fpr=max(p[b][name]['fpr']['mean'] for b in BG[1:]),
                                    worst_tpr=min(p[b][name]['tpr']['mean'] for b in BG[1:]),
                                    mean_auc=float(np.mean([p[b]['auc']['mean'] for b in BG[1:]])))
                           for name in cuts}
    m=info['native_limits']['safer']
    info['success']=m['worst_fpr']<=.05 and m['worst_tpr']>=.70
    return info

def report(dst,lock,verify):
    file=dst/'scores.csv.gz'
    log=json.loads((dst/'audit.json').read_text())
    for k,path in [('score_sha256',file),('lock_sha256',lock)]:
        assert hashlib.sha256(path.read_bytes()).hexdigest()==log[k]
    cuts=json.loads(lock.read_text())['cuts']
    d=np.genfromtxt(file,delimiter=',',names=True)
    layout=json.loads((dst/'design.json').read_text())
    P=np.array(layout['ordered_labels'])
    assert np.array_equal(np.unique(d['source']),layout['valid'])
    assert len(d)==len(layout['valid'])*8*8*4*2
    assert np.array_equal(d['catalogue'],d['source']//48)
    i,j=d['source'].astype(int),d['target'].astype(int)
    assert np.array_equal(d['family'],P[i,1]*1000+P[i,2])
    bits=(d['code'].astype(int)[:,None]>>np.arange(3)[None,:])&1
    assert np.array_equal(abs(P[i]-P[j]),bits*np.array([20,200,100]))
    key=((((i*8+d['rep'])*2+d['render'])*4+d['drift'])*8+d['code'])
    assert len(np.unique(key))==len(key)
    result=compute(d,cuts)
    f=dst/'summary.json'
    if verify:assert result==json.loads(f.read_text())
    else:f.write_text(json.dumps(result,sort_keys=True,indent=2,allow_nan=False)+'\n')
    print(result['native_limits'],result['success'])

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('lock',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    report(a.folder,a.lock,a.verify)
