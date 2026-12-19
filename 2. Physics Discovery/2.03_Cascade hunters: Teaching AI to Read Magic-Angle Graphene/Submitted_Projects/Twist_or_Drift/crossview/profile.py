"""Predict held-out columns under an exact training-only nuisance grid."""
from geometry import *
import concurrent.futures,queue
from chreal.engine import _theory_tensor,fit_maps_multi

def card(number,h,lib,Y,W,work,out,limit,chunk):
    import cupy as cp
    S=h.S
    n,nc,nv=Y.shape
    nw=len(W)
    assert 1<=nw<=8
    ns,ng=len(S.shifts),len(S.maps)
    with cp.cuda.Device(number):
        kernel=cp.RawKernel((HERE/'fit.cu').read_text(),'fit')
        pool=cp.get_default_memory_pool()
        pool.set_limit(size=limit*2**20)
        pool.free_all_blocks()
        count=0
        mask=cp.asarray(np.sum(W.astype(int)*(2**np.arange(nw))[:,None],axis=0),dtype=cp.uint8)
        X=cp.asarray(Y,order='C')
        vs,sh,Q=(cp.asarray(x) for x in (S.bias,S.shifts,S.Q))
        while True:
            try:pos,k=work.get_nowait()
            except queue.Empty:break
            nu=lib.items[k]['nu'];nr=len(nu)
            ix=cp.asarray(nearest_index(nu,S.nu_cols),dtype=cp.int32,order='C')
            nodes=cp.asarray(nu)
            best=cp.full((n,nw),cp.inf,cp.float64)
            configs=cp.zeros((n,nw),cp.int64)
            for v,(e,r) in enumerate(S.variants):
                data=cp.asarray(lib.rows(k,S.T_K,S.V_mod,e,r),dtype=cp.float64)
                Yh=_theory_tensor(cp,data,np.float64(lib.w0),np.float64(lib.dw),nodes,vs,sh,Q)
                table=cp.ascontiguousarray(Yh.reshape(ns,nr,nv).transpose(1,0,2)).reshape(nr*ns,nv)
                for lo in range(0,n,chunk):
                    hi=min(n,lo+chunk);u=hi-lo
                    R=X[lo:hi].reshape(u*nc,nv)@table.T
                    V=cp.empty((u,nw,ng*ns),cp.float64)
                    kernel(((ns+127)//128,ng,u),(128,),(R,ix,mask,V,*[np.int32(i) for i in (nc,nr,ng,ns,nw)]))
                    order=V.argmin(2)
                    local=cp.take_along_axis(V,order[:,:,None],axis=2)[:,:,0]
                    use=local<best[lo:hi]
                    configs[lo:hi]=cp.where(use,order+v*ng*ns,configs[lo:hi])
                    best[lo:hi]=cp.minimum(best[lo:hi],local)
                    del R,V
                del data,Yh,table
            event=cp.cuda.Event(block=True,disable_timing=True);event.record();event.synchronize()
            code=configs.get()
            out['code'][:,pos]=np.stack(np.unravel_index(code,(len(S.variants),ng,ns)),axis=2)
            out['loss'][:,pos]=best.get()/W.sum(1)
            count+=1
        return dict(number=int(number),jobs=count,peak_pool_mib=round(pool.total_bytes()/2**20,2))

def fit(h,lib,T,W,devices,items=None,chunk=5,limit=1100):
    items=list(range(len(lib))) if items is None else list(items)
    n=len(T);z=(n,len(items),len(W))
    out=dict(loss=np.full(z,np.nan),code=np.full((*z,3),-1,dtype=np.int32))
    work=queue.Queue()
    for pos,k in enumerate(items):work.put((pos,k))
    start=time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(devices)) as pool:
        jobs=[pool.submit(card,i,h,lib,T,W,work,out,limit,chunk) for i in devices]
        info=[p.result() for p in jobs]
    assert np.isfinite(out['loss']).all() and (out['code']>=0).all()
    return out,dict(devices=info,elapsed=time.monotonic()-start)

def columns(h,lib,i,code):
    """Literal scalar interpolation in energy. Reconstruct all columns for a single chosen setting."""
    S=h.S
    v,g,s=code
    e,r=S.variants[v]
    nu=lib.items[i]['nu']
    # Use the same searchsorted lower-index tie convention as the standard inverse.
    k=nearest_index(nu,S.nu_cols[g])
    d,t=S.shifts[s]
    rows=lib.rows(i,S.T_K,S.V_mod,e,r)
    unique,inverse=np.unique(k,return_inverse=True)
    predicted=np.array([np.interp(h.bias-d-t*nu[j],lib.w,rows[j]) for j in unique])[inverse]
    return unit(predicted-(predicted@S.Q)@S.Q.T)

def readout(h,T,W,lib,res,items=None,truth=None):
    if items is None:items=np.arange(len(lib))
    items=np.asarray(items)
    if truth is None:
        winner=items[res['loss'][:,items].argmin(1)]
    else:
        winner=np.broadcast_to(np.array(truth)[:,None],(len(T),len(W)))
    pred=np.full_like(T,np.nan)
    records=[]
    for b in range(len(T)):
        per=[]
        for j,tr in enumerate(W):
            k=int(winner[b,j]);cfg=res['code'][b,k,j]
            Y=columns(h,lib,k,cfg)
            q=loss(Y,T[b])
            assert abs(float(q[tr].mean())-res['loss'][b,k,j])<2.e-8
            val=h.evaluation[j]
            pred[b,val]=Y[val]
            per.append(dict(name=lib.names[k],material=k,config=cfg.tolist(),
                            train=float(q[tr].mean()),test=float(q[val].mean())))
        records.append(per)
    assert np.isfinite(pred).all()
    return pred,records

def verify(h,lib,devices):
    rng=np.random.default_rng(SEED+31)
    X=rng.normal(size=(2,*h.X.shape))
    T=h.transform(X)
    W=h.masks()
    choice=[0,5,45,84]
    gold=fit_maps_multi(lib,h.S,X,W,devices=devices,dtype=np.float64,topk=1,items=choice)
    best=gold['tk_tot'][:,:,:,0].transpose(2,0,1)
    cfg=gold['tk_cfg'][:,:,:,0].transpose(2,0,1,3)
    z,meta=fit(h,lib,T,W,devices,choice)
    d=np.abs(best-z['loss'])
    assert d.max()<2.e-9,d.max()
    same=(cfg==z['code']).all(3)
    qerr=0.
    for i,k in enumerate(choice):
        for j in range(len(W)):
            for b in range(len(X)):
                y=columns(h,lib,k,z['code'][b,i,j])
                e=loss(y,T[b])
                if same[b,i,j]:
                    qerr=max(qerr,float(abs(e-gold['tk_col'][i,j,b,0]).max()))
                assert abs(e[W[j]].mean()-z['loss'][b,i,j])<2.e-8
    assert qerr<1.e-6
    # Adversarially overwrite all forbidden observations for every fold.
    V=np.repeat(T[:1],len(W),axis=0)
    for i,mask in enumerate(W):
        V[i,~mask]=unit(rng.normal(size=V[i,~mask].shape))
    check,_=fit(h,lib,V,W,devices,choice)
    for i,mask in enumerate(W):
        assert np.array_equal(check['code'][i,:,i],z['code'][0,:,i])
        assert np.max(abs(check['loss'][i,:,i]-z['loss'][0,:,i]))<1.e-10
    return dict(max_diff=float(d.max()),column_diff=qerr,same=int(same.sum()),checked=int(same.size),
                bands=len(W),materials=choice,accelerators=meta['devices'])

if __name__=='__main__':
    lib=Library()
    for key in KEYS:
        res=verify(Field(key),lib,[0,1,2,3])
        save(Path('crosspred')/('test_physics_'+key+'.json'),res)
        print(key,res,flush=True)
