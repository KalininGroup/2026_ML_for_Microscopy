"""Reproducible time-capped benchmark. Reference access only in offline scoring."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1'
os.environ['OMP_NUM_THREADS']='1'
import csv
import time
from pathlib import Path
import json
import h5py
import numpy as np
from plant import load, instrument
from policy import acquire, METHODS
from reconstruct import reconstruct,INDEX,HEIGHT

OUT = Path('runs/confirm')
OUT.mkdir(exist_ok=True,parents=True)
CASES = {'clean':(0,(0.,0.,0.)), 'noise':(1,(0.,0.,0.)),
         'drift':(1,(.0015,-.0015,.0004)), 'severe':(3,(.004,-.004,.0015))}


def reference():
    cache = OUT/'targets.npz'
    if not cache.exists() or cache.stat().st_mtime_ns < Path('runs/gate.h5').stat().st_mtime_ns:
        with h5py.File('runs/gate.h5') as h:
            u,f = [h[key][6:195:4,6:195:4,:601][...,HEIGHT].astype(float) for key in ('U_eV','F_pN')]
            np.savez(cache,u=u*1000,f=f)
    with np.load(cache) as ref:
        return ref['u'],ref['f']


def local(u,f):
    return u[...,:21]-u[...,20,None]-(4-HEIGHT[:21]*.01)*f[...,20,None]*.624150907


def score(predicted,truth):
    u,f,_ = predicted
    e = u-truth[0]
    rmse = lambda x:float(np.mean(x*x)**.5)
    # Alternating spatial blocks for descriptive, within-image calibration.
    y,x = np.indices(e.shape[:2])
    cal = (x//8+y//8)%2==0
    q = np.quantile(abs(e[cal]),.9,axis=0,method='higher')
    return dict(local=rmse(local(u,f)-local(*truth)),rmse=rmse(e),surface=rmse(e[...,0]),force=rmse(f-truth[1]),
                coverage=np.mean(abs(e[~cal])<=q),width=2*q.mean())


def run(data,truth,method,cap,case,seed):
    name = f'{case}_{seed}_{cap}_{method}'
    trace = OUT/(name+'.csv')
    history = acquire(instrument(data,*CASES[case][::-1],seed),method,cap)
    with trace.open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('t_s x_A y_A z_A dwell_s action drive_Hz phase_rad estimated_Hz'.split())
        writer.writerows(history)
    predicted = reconstruct(history)
    np.savez(OUT/(name+'.npz'),u=predicted[0],f=predicted[1],df=predicted[2])
    return dict(method=method,cap=cap,case=case,seed=seed,seconds=history[-1][0],
                points=len(history),**score(predicted,truth))


if __name__=='__main__':
    start = time.perf_counter()
    print('PID',os.getpid(),time.ctime(),flush=True)
    data = load()
    truth = reference()
    jobs = [(m,b,'clean',2026) for b in (30,60,120,180) for m in METHODS]
    jobs += [(m,120,c,s) for c in ('noise','drift','severe') for s in (2031,2032,2033,2034,2035) for m in METHODS]
    with (OUT/'scores.jsonl').open('w') as stream:
        for i,job in enumerate(jobs,1):
            stats = run(data,truth,*job)
            print(json.dumps(stats,allow_nan=False),file=stream,flush=True)
            print(i,job,round(stats['rmse'],3),round(time.perf_counter()-start,2),flush=True)
