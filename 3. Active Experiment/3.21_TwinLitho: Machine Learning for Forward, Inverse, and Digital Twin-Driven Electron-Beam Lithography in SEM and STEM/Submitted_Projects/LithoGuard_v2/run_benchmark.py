"""Run original benchmark splits with official-style baseline and LithoGuard."""
import os
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
import numpy as np
from scipy.ndimage import convolve1d
from dataclasses import replace
from time import perf_counter
from pathlib import Path
import csv, json,argparse
from twinlitho import *
SIZE=80
SEED=2026
from lithoguard import optimize

def features(m,t):
    adj=t.adjoint(m)
    c=convolve1d(convolve1d(m,t.core,axis=0,mode='constant'),t.core,axis=1,mode='constant')
    return np.stack([np.ones_like(m),m,adj,c,adj**2,m*adj],axis=-1).reshape(-1,6)
def fit_regressor(twin):
    rng=np.random.default_rng(SEED)
    # Replicate earlier notebook draws that precede the baseline training.
    rng.normal(size=(2,SIZE,SIZE))
    rng.normal(0,.04,140)
    xs=[];ys=[]
    for family in ('lines','dots','rings'):
        for seed in range(12):
            m=geometry(family,seed); label=twin.inverse(m)[0];ids=rng.choice(m.size,1800,replace=False)
            xs.append(features(m,twin)[ids]);ys.append(label.ravel()[ids])
    x,y=np.concatenate(xs),np.concatenate(ys)
    return np.linalg.solve(x.T@x/len(x)+.005*np.diag([0,1,1,1,1,1]),x.T@y/len(x))
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--quick',action='store_true');args=ap.parse_args()
    out=Path(__file__).parent/'results';out.mkdir(exist_ok=True)
    p=Process(dx=2,dy=-1);t=TwinLitho(p)
    weights=fit_regressor(t)
    def predict(m):return np.clip((features(m,t)@weights).reshape(m.shape),0,p.cap)
    methods={'Uniform':lambda m:1.6*m,'Physics 35':lambda m:t.inverse(m)[0], 'Physics 70':lambda m:t.inverse(m,steps=70)[0],
            'ML':predict,'ML + refine 5':lambda m:t.inverse(m,steps=5,initial=predict(m))[0],
            'LithoGuard nominal':lambda m:optimize(m,t,False),
            'LithoGuard robust':lambda m:optimize(m,t,True)}
    test=[(f,s) for f in ('lines','dots','rings') for s in range(100,104)]
    unseen=[('bowtie',s) for s in range(200,208)]
    shifted=TwinLitho(replace(p,dx=4,dy=0,gain=.87,core=1.35))
    splits=[('Held-out layouts',test,t),('Unseen bowties',unseen,t),('Process shift',test,shifted)]
    rows=[];cache={};examples={}
    for split,cases,e in splits:
        for f,s in (cases[:3] if args.quick else cases):
            m=geometry(f,s)
            for name,fun in methods.items():
                key=f,s,name
                if key not in cache:
                    start=perf_counter();d=fun(m);ms=(perf_counter()-start)*1000
                    assert np.isfinite(d).all() and d.min()>=0 and d.max()<=p.cap+1e-9
                    cache[key]=(d,ms)
                d,ms=cache[key]; mask=e.forward(d)>=1; valid=m.astype(bool)
                scores=metrics(mask,m,p.pitch)
                rows.append(dict(split=split,family=f,seed=s,method=name,ms=ms,mean_dose=float(d.mean()),missed=int((valid&~mask).sum()),unwanted=int((~valid&mask).sum()),**scores))
                if f=='bowtie' and s==200:examples[name]=[d,mask]
            print(split,f,s,flush=True)
    with (out/'benchmark.csv').open('w',newline='') as fh:
        writer=csv.DictWriter(fh,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    summary=[]
    for split,_,_ in splits:
        for name in methods:
            rs=[r for r in rows if r['split']==split and r['method']==name]
            edge=[r['edge_nm'] for r in rs if np.isfinite(r['edge_nm'])]
            summary.append(dict(split=split,method=name,n=len(rs),IoU=float(np.mean([r['IoU'] for r in rs])),Dice=float(np.mean([r['Dice'] for r in rs])),edge_nm=float(np.mean(edge)) if edge else None,missing_contours=len(rs)-len(edge),mean_dose=float(np.mean([r['mean_dose'] for r in rs])),ms=float(np.mean([r['ms'] for r in rs]))))
    (out/'summary.json').write_text(json.dumps(summary,indent=2))
    for r in summary:print(r)
    if examples:
        arrays={'target':geometry('bowtie',200)}
        for name,(dose,mask) in examples.items():arrays[name+'_dose']=dose;arrays[name+'_mask']=mask
        np.savez_compressed(out/'bowtie_example.npz',**arrays)
    # Fixed worst robust case in shifted split, both nominal and shift outcome
    worst=min((r for r in rows if r['split']=='Process shift' and r['method']=='LithoGuard robust'),key=lambda r:r['IoU'])
    f,s=worst['family'],worst['seed'];m=geometry(f,s);d=cache[f,s,'LithoGuard robust'][0]
    np.savez_compressed(out/'failure_case.npz',target=m,dose=d,nominal=t.forward(d)>=1,shifted=shifted.forward(d)>=1)
if __name__=='__main__':main()
