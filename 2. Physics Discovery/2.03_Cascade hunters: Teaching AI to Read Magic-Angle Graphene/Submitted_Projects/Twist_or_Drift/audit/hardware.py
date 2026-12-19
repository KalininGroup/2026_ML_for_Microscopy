"""A full-grid wall-clock check on identical inputs. Linux, with optional CuPy and four GPUs.

Run inside the project, setting CASCADE_HUNTERS_DATA. No ground truth is used or reported.
"""
from pathlib import Path
import os, time, sys, json, statistics, argparse, multiprocessing as mp
from datetime import datetime, timezone
for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.engine import fit_maps
from chreal.library import Library
from chreal.panels import load_panel
from chreal.realfit import select, make_search

def cpu_part(indices):
    fit=fit_maps(lib, search, signal, items=indices, devices=None, dtype=np.float64, topk=32)
    return fit['items'], fit['tk_tot'][:,0,0], fit['tk_cfg'][:,0,0,:]

def cpu(n):
    if n==1:
        return cpu_part(list(range(len(lib))))[1:]
    with mp.get_context('fork').Pool(n) as pool:
        parts=pool.map(cpu_part, [part.tolist() for part in np.array_split(np.arange(len(lib)),n)])
    ind,loss,cfg=map(np.concatenate,zip(*parts))
    return loss[np.argsort(ind)],cfg[np.argsort(ind)]

def numeric_check(ref,current):
    a,c=ref
    b,d=current
    assert a.shape==b.shape==(86,) and np.all(np.isfinite(b))
    return dict(max_abs_loss=float(np.max(np.abs(a-b))),
                same_best=bool(a.argmin()==b.argmin()),
                equal_top10=bool(np.array_equal(a.argsort()[:10], b.argsort()[:10])),
                equal_nuisance_choices=int(np.sum(np.all(c==d, axis=1))))

def main():
    global lib, search, signal
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',required=True,type=Path)
    parser.add_argument('--cpu',type=int,nargs='+',default=[1,6,12])
    parser.add_argument('--cpu-reps',default=1,type=int)
    parser.add_argument('--gpu-reps',default=3,type=int)
    args=parser.parse_args()
    args.out.parent.mkdir(parents=True,exist_ok=True)
    lib=Library()
    assert len(lib)==86
    panel=load_panel('oh2021','fig1c')
    bias,gate,signal,_=select(panel)
    search=make_search(panel,bias,gate)
    rec=dict(utc_start=datetime.now(timezone.utc).isoformat(),panel=panel['key'],
             grid=search.describe(),cascades=len(lib),topk=32,runs={},
             protocol='Same full panel and 86 candidates per timed call. Excludes initial data loading and warmup. Includes process startup for parallel CPU and GPU synchronization and transfers. One BLAS thread per worker. Shared workstation.')
    def keep(label,seconds,check):
        rec['runs'][label]=dict(seconds=seconds,median_s=statistics.median(seconds),**check)
        args.out.write_text(json.dumps(rec,indent=2)+'\n')
        print(label,rec['runs'][label],flush=True)
    cpu_part([0,1])
    ref=None
    for n in args.cpu:
        dt=[]
        for _ in range(args.cpu_reps):
            start=time.perf_counter()
            result=cpu(n)
            dt.append(round(time.perf_counter()-start,5))
            if ref is None:ref=result
        keep(f'cpu_{n}_float64',dt,numeric_check(ref,result))
    if args.gpu_reps:
        import cupy as cp
        devices=(0,1,2,3)
        rec['gpu_names']=[cp.cuda.runtime.getDeviceProperties(i)['name'].decode() for i in devices]
        for dtype in [np.float64,np.float32]:
            fit_maps(lib,search,signal,devices=devices,items=list(range(8)),dtype=dtype,topk=32)
            dt=[];checks=[]
            for _ in range(args.gpu_reps):
                start=time.perf_counter()
                fit=fit_maps(lib,search,signal,devices=devices,dtype=dtype,topk=32)
                dt.append(round(time.perf_counter()-start,5))
                assert all(fit['timing']['per_device'][str(d)]['cascades']>0 for d in devices)
                checks.append(numeric_check(ref,(fit['tk_tot'][:,0,0],fit['tk_cfg'][:,0,0,:])))
            check=dict(max_abs_loss=max(s['max_abs_loss'] for s in checks),
                       same_best=all(s['same_best'] for s in checks),
                       equal_top10=all(s['equal_top10'] for s in checks),
                       equal_nuisance_choices=min(s['equal_nuisance_choices'] for s in checks))
            keep('gpu_4_'+dtype.__name__,dt,check)
    rec['utc_end']=datetime.now(timezone.utc).isoformat()
    args.out.write_text(json.dumps(rec,indent=2)+'\n')

if __name__=='__main__':main()
