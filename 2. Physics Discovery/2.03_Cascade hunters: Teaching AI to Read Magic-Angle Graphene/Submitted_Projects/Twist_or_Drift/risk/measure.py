"""Measure each cube once per replicate. Predictions see measurements only."""
from pathlib import Path
import argparse, csv, gzip, hashlib, io, json, sys, itertools
import numpy as np
from scipy.special import logsumexp
from calibrate import sha
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'specificity'))
from materials import (Library, add_grid, eligibility, TheoryCascade, UNIFORM, interpolate,
                       DRIFTS, dump)
from combinations import BITS, generate
import combinations
from mixed_network import TRIALS, images, recover, setup, path, apply, torch
from stats import report

def ordered():
    return [(t,e,r) for i in [0,1] for t in range(1005+i*10,1076,20)
            for e in range(425+i*50,976,100) for r in (725+i*50,825+i*50)]

def inputs(folder):
    lib=Library(wcrop=110,names=[])
    required=ordered()
    checks={}
    casc={}
    for f in sorted(folder.glob('*/finished.json')):
        meta=json.loads(f.read_text())
        key=tuple(int(round(meta[k]*m)) for k,m in zip(('theta','eps','w0w1'),(1000,100,1000)))
        assert key in required and key not in checks
        err=add_grid(lib,f.parent,'gpu')
        if err:checks[key]=err;continue
        row=eligibility(lib.items[-1])
        checks[key]=row
        if row['eligible']:casc[key]=lib.cascade(len(lib)-1)
    assert len(checks)==96
    idx=np.array([i for i,k in enumerate(required) if k in casc])
    P=np.asarray(required)
    combinations.STEP=np.array([20,200,100])
    edges=combinations.corners(P[idx])
    table={int(idx[i]):idx[C] for i,C in edges.items()}
    for i,options in table.items():
        assert (options//48==i//48).all()
        assert np.all(np.abs(P[options]-P[i])==BITS*combinations.STEP)
    mat={i:casc[required[i]] for i in idx}
    uni={i:TheoryCascade(q.w,UNIFORM,*interpolate(q,UNIFORM),q.meta) for i,q in mat.items()}
    design=dict(ordered_labels=required,seed=912436,reps=8,drifts=DRIFTS,
                screen=[dict(label=k,**checks[k]) for k in required],
                valid=list(table),directions=[len(c) for c in table.values()])
    return design,table,(mat,uni)

def models(dev,folder,lock):
    nets={}
    for arm in ('local','context'):
        nets[arm]=[]
        for seed in TRIALS:
            stem=path(folder,'both33',arm,seed)
            net,info=recover(stem,dev)
            assert lock['weights']['mixed_'+stem.name]==info['weights']
            nets[arm].append(net)
    return nets

def inference(X,Y,nets,dev,rep):
    N=8*len(X)
    orders=np.random.default_rng([912438,rep]).permutation(N)
    idx=torch.from_numpy(orders).to(dev)
    outputs=[]
    delta=0.
    with torch.inference_mode():
        for arm,group in nets.items():
            Z=images(X,Y,arm,dev)
            for net in group:
                y=apply(net,Z)
                trial=apply(net,Z.index_select(0,idx).contiguous(memory_format=torch.channels_last))[np.argsort(orders)]
                delta=max(delta,float(np.max(np.abs(trial-y))))
                outputs.append(y.astype(float))
            del Z
    assert delta<.0003
    M=np.mean(outputs,axis=0)
    assert M.shape==(N,8) and np.isfinite(M).all()
    return (logsumexp(M[:,1::2],axis=1)-logsumexp(M[:,::2],axis=1)).reshape(-1,8),delta

def run(a):
    dev=setup(a.device)
    lock=json.loads(a.lock.read_text())
    assert lock['plan']==sha(Path(__file__).with_name('PLAN.md'))
    nets=models(dev,a.models,lock)
    out=a.out;out.mkdir(exist_ok=True,parents=True)
    if a.check:
        # Exact equivalence to the previous saved predictions for one replicate.
        data=a.check/'rep000.npz'
        with np.load(data,allow_pickle=False) as z:
            score,delta=inference(z['survey'],z['target'],nets,dev,0)
        ref=np.genfromtxt(a.table,delimiter=',',names=True)['s_mixed'][:score.size]
        diff=float(np.max(abs(score.ravel()-ref)))
        assert diff<.0003,diff
        dump(out/'check.json',dict(input=sha(data),scores=sha(a.table),deviation=diff,
                                   permutation_delta=delta,observations=score.size,weights=len(lock['weights'])))
        print('pilot',diff,delta,len(ref))
        return
    assert a.grid
    meta,table,materials=inputs(a.grid)
    meta.update(lock=sha(a.lock))
    dump(out/'design.json',meta)
    print('Eligible',len(table),flush=True)
    records=io.StringIO(newline='')
    wr=csv.writer(records,lineterminator='\n')
    wr.writerow(['catalogue','source','target','family','rep','drift','render','code','outside','score'])
    audit=[]
    labels=np.array(meta['ordered_labels'])
    for rep in range(meta['reps']):
        rows=[b for i,c in table.items() for b in generate(meta['seed'],rep,i,c,materials,False)]
        X=np.stack([r['survey'] for r in rows]);Y=np.stack([r['target'] for r in rows])
        assert len(X)==len(table)*8
        score,delta=inference(X,Y,nets,dev,rep)
        audit.append(dict(n=score.size,permutation_delta=delta,arrays_sha256=[
            hashlib.sha256(np.ascontiguousarray(m).tobytes()).hexdigest() for m in (X,Y)]))
        for r,v in zip(rows,score):
            i=r['origin']
            group=int(labels[i,1]*1000+labels[i,2])
            for code,s in enumerate(v):
                j=int(r['material'][code])
                assert np.array_equal(np.abs(labels[j]-labels[i]),BITS[code]*combinations.STEP)
                extra=int(r['extent0'][0]+r['extent'][code,0])
                wr.writerow([i//48,i,j,group,rep,r['drift'],r['render'],code,extra,float(s)])
        print('rep',rep,'predictions',score.size,'shuffle error',delta,flush=True)
        del rows,X,Y
    dst=out/'scores.csv.gz'
    dst.write_bytes(gzip.compress(records.getvalue().encode(),mtime=0))
    dump(out/'audit.json',dict(by_rep=audit,score_sha256=sha(dst),lock_sha256=sha(a.lock)))
    report(out,a.lock,False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--models',type=Path,required=True)
    p.add_argument('--lock',type=Path,required=True)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--grid',type=Path)
    p.add_argument('--device',default='2')
    p.add_argument('--check',type=Path)
    p.add_argument('--table',type=Path)
    run(p.parse_args())
