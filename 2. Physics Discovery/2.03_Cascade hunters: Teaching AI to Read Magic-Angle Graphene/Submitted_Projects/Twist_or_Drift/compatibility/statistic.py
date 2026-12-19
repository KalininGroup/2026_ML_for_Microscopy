"""Profile every nuisance for a single material on a batch of observed or rendered panels."""
from simulate import np
from profile_gate import KERNEL
from chreal.engine import _theory_tensor,nearest_index


def project(A,Q):
    import cupy as cp
    X=A@Q
    residual=A-X@Q.T
    z=cp.linalg.norm(residual,axis=-1,keepdims=True)
    return (residual/cp.where(z>0,z,1.)).astype(cp.float32)


def statistic(lib,k,S,X):
    import cupy as cp
    cuda=cp.RawKernel(KERNEL,'sum_loss')
    nu=lib.items[k]['nu']
    n,ncol,nv=X.shape
    nr,ng,ns=len(nu),len(S.maps),len(S.shifts)
    assert len(S.variants)*ng*ns==405756
    H=cp.ascontiguousarray(X)
    assert H.dtype==cp.float32
    vs,sh,Q,nodes=[cp.asarray(t,dtype=cp.float32) for t in (S.bias,S.shifts,S.Q,nu)]
    idx=cp.asarray(nearest_index(nu,S.nu_cols),dtype=cp.int32,order='C')
    best=cp.full(n,cp.inf,dtype=cp.float32)
    batch=max(1,4200//ncol)
    for smooth,r in S.variants:
        y=cp.asarray(lib.rows(k,S.T_K,S.V_mod,smooth,r),dtype=cp.float32)
        T=_theory_tensor(cp,y,np.float32(lib.w0),np.float32(lib.dw),nodes,vs,sh,Q)
        W=cp.ascontiguousarray(T.reshape(ns,nr,nv).transpose(1,0,2)).reshape(nr*ns,nv)
        for start in range(0,n,batch):
            stop=min(n,start+batch)
            h=stop-start
            R=H[start:stop].reshape(h*ncol,nv)@W.T
            V=cp.empty((h,ng,ns),dtype=cp.float32)
            cuda(((ns+127)//128,ng,h),(128,),
                 (R,idx,V,np.int32(h),np.int32(ncol),np.int32(nr),np.int32(ng),np.int32(ns)))
            cp.minimum(best[start:stop],V.min((1,2)),out=best[start:stop])
            del R,V
        del y,T,W
    return best
