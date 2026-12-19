"""Profile every translated observation window without rerendering any pixels."""
import numpy as np
from pathlib import Path
import json,time,sys,queue,concurrent.futures,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from chreal.engine import _theory_tensor,nearest_index,prep_maps,Search
from chreal.library import Library
from noiseless import observations,axes
from transfer import truth
from verify_noiseless import check
from generate_profiles import write,array_hash
KERNEL=Path(__file__).with_suffix('.cu').read_text()

def scan(lib,S,X,devices):
    A=prep_maps(X,S.Q)
    n,ncol,nv=A.shape
    ng,ns=len(S.maps),len(S.shifts)
    assert ncol==65 and ns<=128 and np.allclose(S.maps[ng//2],[0.,9.5]) and np.allclose(S.shifts[ns//2],0.)
    win=17
    nw=ncol-win+2
    prof=np.full((n,nw,len(lib),ng),np.inf)
    fixed=np.full((n,nw,len(lib)),np.inf)
    todo=queue.Queue()
    for k in range(len(lib)):todo.put(k)
    def worker(device):
        import cupy as cp
        with cp.cuda.Device(device):
            cp.get_default_memory_pool().set_limit(size=1000*2**20)
            done=cp.cuda.Event(block=True,disable_timing=True)
            cuda=cp.RawKernel(KERNEL,'sliding')
            C,vs,sh,Q=(cp.asarray(x,dtype=cp.float64) for x in (A,S.bias,S.shifts,S.Q))
            Y=cp.empty((n,nw,ng,ns),cp.float64)
            count=0
            while True:
                try:k=todo.get_nowait()
                except queue.Empty:return count
                nu=lib.items[k]['nu']; nr=len(nu)
                nodes=cp.asarray(nu,cp.float64)
                ix=cp.asarray(nearest_index(nu,S.nu_cols),cp.int32,order='C')
                result=cp.full((n,nw,ng),cp.inf,cp.float64)
                for sE,r in S.variants:
                    rows=cp.asarray(lib.rows(k,S.T_K,S.V_mod,sE,r),cp.float64)
                    H=_theory_tensor(cp,rows,np.float64(lib.w0),np.float64(lib.dw),nodes,vs,sh,Q)
                    W=cp.ascontiguousarray(H.reshape(ns,nr,nv).transpose(1,0,2)).reshape(nr*ns,nv)
                    R=C.reshape(n*ncol,nv)@W.T
                    cuda((ng,n),(128,),(R,ix,Y,*[np.int32(u) for u in (ncol,nr,ng,ns,win)]))
                    cp.minimum(result,Y.min(3),out=result)
                    if sE==0.:
                        known=Y[:,:,ng//2,ns//2].copy()
                    del H,W,R,rows
                done.record();done.synchronize()
                fixed[:,:,k]=known.get()
                prof[:,:,k]=result.get()
                count+=1
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        counts=list(pool.map(worker,devices))
    assert sum(counts)==len(lib) and np.isfinite(prof).all() and np.isfinite(fixed).all()
    return prof,fixed,counts

def summarize(rows):
    out={}
    for key in ['profiled','fixed']:
        obs=[r[key] for r in rows if r['left_V'] is not None]
        dif=np.array([round(r['target'][0]-r['survey'][0],5) for r in obs])
        estimates=np.array([r['target'][0] for r in obs])
        val=dict(n=len(obs),moved=int(np.count_nonzero(dif)),mean_abs_change=float(np.abs(dif).mean()),
                 max_abs_change=float(np.abs(dif).max()),low=float(estimates.min()),high=float(estimates.max()),
                 hist={str(t):int((estimates==t).sum()) for t in np.unique(estimates)})
        for score in ('free','shared','fixed_gate'):
            z=np.array([r[score] for r in obs])
            val[score]=dict(positive=int(sum(z>0)),over_001=int(sum(z>.01)),min=float(z.min()),max=float(z.max()))
        out[key]=val
    return out

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--offgrid',type=Path,required=True)
    parser.add_argument('--check',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    parser.add_argument('--devices',default='0,1,2,3')
    a=parser.parse_args()
    devices=list(map(int,a.devices.split(',')))
    ref=json.loads(a.check.read_text())['evaluations']
    lib=Library();P=lib.labels()
    X=[];labels=[]
    for mode in ('native','common'):
        group,keys,_=truth('null',lib,a.offgrid,mode)
        for obj,key in zip(group,keys):
            y,volts,gates=observations(obj)
            X.append(y);labels.append(mode+'_'+key)
    u,v=axes('wide')
    wide=np.stack(X)[:,np.searchsorted(volts,u)][:,:,np.searchsorted(gates,v)]
    out=dict(sha256=array_hash(wide),samples={k:[] for k in labels},gpu=[],summary={})
    discrepancies=[]
    for width in (40,30,20,10):
        start=time.perf_counter()
        cols=np.abs(u)<=width
        S=Search(u[cols],v,0.,9.5,11.6,1.,r_cf=(1.,))
        Z,F,counts=scan(lib,S,wide[:,cols,:],devices)
        if width==40:base=Z[:,-1].copy();known=F[:,-1].copy()
        out['gpu'].append(dict(width=width,items=counts,seconds=time.perf_counter()-start))
        for q,k in enumerate(labels):
            for j in range(50):
                left=None if j==49 else int(v[j])
                r=check(base[q],Z[q,j],P);f=check(known[q,:,None],F[q,j,:,None],P)
                out['samples'][k].append(dict(bias_limit_mV=width,left_V=left,profiled=r,fixed=f))
                if (width in [10,40]) and (j in [0,49]) and k.endswith('_qmc'):
                    name={(40,49):'wide',(40,0):'gate_subset',(10,0):'exact_subset',(10,49):'bias_subset'}[(width,j)]
                    prev=ref[name]['records'][k]
                    for current,ans in ((r,prev),(f,prev['all_nuisance_fixed'])):
                        assert current['target']==ans['target'] and current['survey']==ans['survey']
                        for key in ('free','shared','loss','fixed_gate'):
                            discrepancies.append(abs(current[key]-ans[key]))
        print(width,counts,round(time.perf_counter()-start,2),max(discrepancies),flush=True)
    assert len(discrepancies)==64 and max(discrepancies)<1e-10
    out['n_cross_checks']=len(discrepancies)
    out['max_abs_deviation']=max(discrepancies)
    for k,records in out['samples'].items():
        out['summary'][k]=dict(all=summarize(records),by_width={str(w):summarize([r for r in records if r['bias_limit_mV']==w]) for w in [40,30,20,10]})
        r=out['summary'][k]['all']
        print(k,[(m,s['moved'],s['free']['positive'],s['shared']['positive'],s['low'],s['high']) for m,s in r.items()])
    write(a.out,out)
if __name__=='__main__':main()
