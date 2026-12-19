"""Profile target spectral losses conditional on every physically admissible affine gate.

The matched NumPy reference is intentionally simple. The CUDA version fuses the gather,
clipping and sum and reuses the same broadened spectra across noisy counterfactuals.
"""
import numpy as np
from pathlib import Path
import time,queue,concurrent.futures
from chreal.engine import Search, prep_maps, nearest_index, _theory_tensor, fit_maps
from pairs import axes

def search(kind, small=False):
    v,g=axes(kind)
    kw={} if not small else dict(sigma_E=(0.,2.), r_cf=(0.,.3), dE0=(-1.,0.,1.),
                  gamma=(-.5,0.,.5), dVcnp=(-1.,0.,1.), dV_rel=(-.04,0.,.04))
    return Search(v,g,0.,9.5,4.,1.,**kw)

KERNEL=r"""
extern "C" __global__ void sum_loss(const float* __restrict__ R, const int* __restrict__ idx,
                                   float* __restrict__ dest, int nobs, int ncol, int nrow, int ng, int ns){
 int b=blockIdx.z, g=blockIdx.y, s=blockIdx.x*blockDim.x+threadIdx.x;
 if (s>=ns || b>=nobs || g>=ng) return;
 float loss=0.f;
 for(int col=0;col<ncol;col++){
   int r=idx[g*ncol+col];
   const float z=fmaxf(0.f,R[((b*ncol+col)*nrow+r)*ns+s]);
   loss=fmaf(-z,z,loss+1.0f);
 }
 dest[(b*ng+g)*ns+s]=loss/ncol;
}
"""

def gold(lib,S,X,items):
    """Independent float64 computation using the full tables in the core engine."""
    output=[]
    for i in items:
        f=fit_maps(lib,S,X,devices=None,items=[i],dtype=np.float64,topk=1,want_tables=True)
        output.append(f['tables'][0].min(axis=(0,3)))
    return np.stack(output,1)

def _card(i,lib,S,A,jobs,dst,chunk,limit):
    import cupy as cp
    with cp.cuda.Device(i):
        start=time.perf_counter()
        pool=cp.get_default_memory_pool()
        pool.set_limit(size=limit*2**20)
        pool.free_all_blocks()
        free,total=cp.cuda.Device(i).mem_info
        if free<850*2**20:raise RuntimeError('Insufficient free GPU memory for this chunk')
        cuda=cp.RawKernel(KERNEL,'sum_loss')
        nobs,ncol,nv=A.shape
        ng,ns=len(S.maps),len(S.shifts)
        X=cp.asarray(A,dtype=cp.float32,order='C')
        vs,sh,Q=(cp.asarray(x,dtype=cp.float32) for x in (S.bias,S.shifts,S.Q))
        count=0
        while True:
            try:ii,k=jobs.get_nowait()
            except queue.Empty:break
            nu=lib.items[k]['nu']
            nodes=cp.asarray(nu,dtype=cp.float32)
            ix=cp.asarray(nearest_index(nu,S.nu_cols),dtype=cp.int32,order='C')
            nr=len(nu)
            result=cp.full((nobs,ng),cp.inf,dtype=cp.float32)
            for sE,r in S.variants:
                Y=cp.asarray(lib.rows(k,S.T_K,S.V_mod,sE,r),dtype=cp.float32)
                H=_theory_tensor(cp,Y,np.float32(lib.w0),np.float32(lib.dw),nodes,vs,sh,Q)
                W=cp.ascontiguousarray(H.reshape(ns,nr,nv).transpose(1,0,2)).reshape(nr*ns,nv)
                for lo in range(0,nobs,chunk):
                    hi=min(nobs,lo+chunk)
                    n=hi-lo
                    R=X[lo:hi].reshape(n*ncol,nv)@W.T
                    V=cp.empty((n,ng,ns),dtype=cp.float32)
                    cuda(((ns+127)//128,ng,n),(128,),
                         (R,ix,V,np.int32(n),np.int32(ncol),np.int32(nr),np.int32(ng),np.int32(ns)))
                    cp.minimum(result[lo:hi], V.min(axis=2),out=result[lo:hi])
                    del R,V
                del W,H,Y
            dst[:,ii,:]=cp.asnumpy(result)
            count+=1
        cp.cuda.get_current_stream().synchronize()
        return dict(gpu=i,model=cp.cuda.runtime.getDeviceProperties(i)['name'].decode(),
                    items=count,seconds=round(time.perf_counter()-start,4),
                    pool_mib=round(pool.total_bytes()/2**20,2))

def profile(lib,S,X,devices=(0,1,2,3),items=None,chunk=32,limit=1536):
    start=time.perf_counter()
    if items is None:items=range(len(lib))
    items=list(items)
    if devices is None:
        res=gold(lib,S,X,items)
        return res,dict(seconds=time.perf_counter()-start,device='cpu64')
    jobs=queue.Queue()
    for j,k in enumerate(items):jobs.put((j,k))
    dst=np.full((len(X),len(items),len(S.maps)),np.nan,np.float32)
    A=np.ascontiguousarray(prep_maps(X,S.Q).astype(np.float32))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs_run=[pool.submit(_card,i,lib,S,A,jobs,dst,chunk,limit) for i in devices]
        results=[f.result() for f in jobs_run]
    assert np.isfinite(dst).all() and -1.e-5<dst.min() and dst.max()<1.001
    assert sum(x['items'] for x in results)==len(items)
    return dst,dict(seconds=time.perf_counter()-start,workers=results,grid=S.describe(),batches=len(X))
