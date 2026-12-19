"""Exhaustive re-fitting for every coalition of four voltage regions.

The mask is fixed in the measured coordinates. The two parts of the
energy spectrum share a line and gain when both are present. Do not
sum their separately fitted residuals in that case.
"""
from pathlib import Path
import numpy as np
import sys, time, argparse, json, concurrent.futures, itertools, threading, functools, os
HERE=Path(__file__).resolve().parents[1]
for v in ['src','extension']:sys.path.insert(0,str(HERE/v))
from analyze_real import (Library,engine,load_panel,select,PANELS,folds,dump,make_search,fit_maps_multi)
from allocation import summarize, REGIONS

LIMITS={'main':(.25,6.),'tight':(.15,4.),'wide':(.30,8.)}

def geometry(panel,condition,small):
    p=load_panel(*PANELS[panel])
    b,g,X,v=select(p)
    S=make_search(p,b,g)
    if small:
        S.shifts=S.shifts[2::13]
        S.variants=S.variants[1::5]
        S.maps=S.maps[2::25]
        S.nu_cols=S.nu_cols[2::25]
    bound,e=LIMITS[condition]
    W=folds(v)
    near=np.abs(v-np.rint(v))<=bound
    inside=abs(b)<=e+1.e-6
    part=((~near).astype(int)+2*W[1]+4*W[2]).astype(np.int32)
    assert min(inside.sum(),(~inside).sum())>=4
    meta={'panel':p['key'],'condition':condition,'bounds':LIMITS[condition],
          'near':[int(t[near].sum()) for t in W], 'interior':[int(t[~near].sum()) for t in W],
          'central_bias':int(inside.sum()),'outer_bias':int((~inside).sum()),'instrument':S.describe()}
    assert min(meta['near']+meta['interior'])>0
    return S,X,W,inside,part,meta

def tensors(xp,S,X,inside):
    out=[]
    for keep in (inside,~inside,np.ones_like(inside)):
        b=S.bias[keep]
        q=engine.poly_basis(b,S.poly_deg)
        out.append((xp.asarray(b),xp.asarray(q),xp.asarray(engine.prep_maps(X[None,keep,:],q)[0])))
    return out

@functools.lru_cache(maxsize=1)
def kernel():
    import cupy
    return cupy.RawKernel(Path(__file__).with_name('collect.cu').read_text(),'sum6')

def grouped(xp,M,idx,part):
    nc,nr,ns=M[0].shape
    ng=len(idx);N=ng*ns
    out=xp.zeros((3,2,3,N),dtype=xp.float64)
    if xp is np:
        for j,k in enumerate(part):
            for i,m in enumerate(M):
                a=m[j,idx[:,j],:].reshape(-1)
                out[0,k%2,i]+=a
                if k//2:out[k//2,k%2,i]+=a
    else:
        kernel()(((N+127)//128,),(128,),
                  (*M,idx,part,np.int32(nc),np.int32(nr),np.int32(ns),np.int32(N),out))
    return out

def one(xp,lib,i,S,tensors,W,part):
    nu=lib.items[i]['nu']
    idx=xp.asarray(engine.nearest_index(nu,S.nu_cols),dtype=xp.int32)
    sh=xp.asarray(S.shifts)
    nd=xp.asarray(nu)
    part=xp.asarray(part)
    cols=len(S.gate)
    ix,iy=np.array([(z%4,z//4) for z in range(16)]).T
    ix=xp.asarray(ix);iy=xp.asarray(iy)
    den=xp.asarray(W.sum(1))[:,None,None]
    N=len(S.maps)*len(S.shifts)
    blank=xp.zeros((3,2,1,N))
    reduced=[]
    for j,(blur,ratio) in enumerate(S.variants):
        rows=xp.asarray(lib.rows(i,S.T_K,S.V_mod,blur,ratio))
        M=[]
        for b,q,Xd in tensors:
            T=engine._theory_tensor(xp,rows,lib.w0,lib.dw,nd,b,sh,q)
            corr=Xd@T.T
            loss=1.-xp.maximum(corr,0.)**2
            M.append(xp.ascontiguousarray(loss.reshape(cols,len(sh),len(nu)).transpose(0,2,1)))
        raw=grouped(xp,M,idx,part)
        partial=xp.concatenate([blank,raw],axis=2)
        masked=(partial[:,0,ix,:]+partial[:,1,iy,:])/den
        assert masked.shape==(3,16,N)
        sel=masked.argmin(axis=-1)
        this=xp.take_along_axis(masked,sel[:,:,None],axis=-1)[:,:,0]
        other=xp.take_along_axis(masked[[0,2,1]],sel[:,:,None],axis=-1)[:,:,0]
        reduced.append(xp.stack([this,other,sel.astype(float)]))
    R=xp.stack(reduced)
    if xp is not np:
        event=xp.cuda.Event(block=True)
        event.record();event.synchronize()
        R=R.get()
    best=R[:,0].argmin(0)
    h,r=np.indices(best.shape)
    tr,te,ids=R.transpose(1,0,2,3)[:,best,h,r]
    cfg=np.stack([best,ids//len(sh),ids%len(sh)],axis=-1).astype(int)
    return tr,te,cfg

def unit(lib,i,S,X,W,inside,part,small=False):
    """Slow check using linear least squares on literal subsets and raw spectra."""
    nu=lib.items[i]['nu']
    idx=np.argmin(abs(S.nu_cols[:,:,None]-nu),axis=2)
    assert np.array_equal(idx,engine.nearest_index(nu,S.nu_cols))
    out=np.full((3,16),np.inf);te=np.zeros_like(out)
    for k,(blur,ratio) in enumerate(S.variants):
        spectra=lib.rows(i,S.T_K,S.V_mod,blur,ratio)
        for t,(zero,slope) in enumerate(S.shifts):
            theory=np.array([np.interp(S.bias-zero-slope*v,lib.w,z) for v,z in zip(nu,spectra)])
            for g,row in enumerate(idx):
                T=theory[row].T
                # Independent weighted residual using ordinary least squares.
                costs=np.zeros((len(row),4))
                for c,mask in zip((1,2,3),(inside,~inside,np.ones_like(inside))):
                    base=np.column_stack([np.ones(mask.sum()),S.bias[mask]])
                    def residual(A):
                        return A[mask]-base@np.linalg.lstsq(base,A[mask],rcond=None)[0]
                    xx=residual(X);yy=residual(T)
                    scale=np.maximum(0,(xx*yy).sum(0)/(yy**2).sum(0))
                    costs[:,c]=((xx-yy*scale)**2).sum(0)/(xx**2).sum(0)
                table=np.array([costs[np.arange(len(row)),np.where(part%2==0,z%4,z//4)] for z in range(16)])
                tot=W@table.T/W.sum(1)[:,None]
                changed=tot<out
                out[changed]=tot[changed]
                te[changed]=tot[[0,2,1]][changed]
    return out,te

def pilot(a):
    import cupy as cp
    lib=Library()
    audit=[]
    for k,i in enumerate((2,31,54,78)):
        S,X,W,inside,part,meta=geometry(k,'main',True)
        with cp.cuda.Device(a.ids[k%len(a.ids)]):
            tr,te,cfg=one(cp,lib,i,S,tensors(cp,S,X,inside),W,part)
        tc,ec,_=one(np,lib,i,S,tensors(np,S,X,inside),W,part)
        u,v=unit(lib,i,S,X,W,inside,part)
        errs=[float(abs(z-ref).max()) for z,ref in [(tr,tc),(te,ec),(tr,u),(te,v)]]
        assert max(errs)<1e-8,errs
        audit.append(dict(errors=errs,material=lib.names[i],geometry=meta))
        print(k,errs,flush=True)
    dump(a.out/'checks.json',audit)

def measure(a):
    import cupy as cp
    lib=Library()
    assert len(lib)==86
    reference=json.loads(a.reference.read_text())['panels']
    for panel in range(4):
        base=None
        for cond in LIMITS:
            save=a.out/(cond+str(panel)+'.npz')
            if save.exists():
                with np.load(save,allow_pickle=False) as z:
                    if cond=='main':base=z['train'][:, :, 15].copy()
                continue
            start=time.monotonic()
            S,X,W,inside,part,meta=geometry(panel,cond,False)
            print(meta['panel'],cond,meta['near'],meta['interior'],flush=True)
            active=iter(range(len(lib)))
            results={}
            def worker(device):
                with cp.cuda.Device(device), cp.cuda.Stream(non_blocking=True):
                    args=tensors(cp,S,X,inside)
                    for i in active:
                        results[i]=one(cp,lib,i,S,args,W,part)
            with concurrent.futures.ThreadPoolExecutor(len(a.ids)) as pool:
                list(pool.map(worker,a.ids))
            train,test,cfg=[np.stack([results[i][j] for i in range(len(lib))]) for j in range(3)]
            if cond=='main':
                base=fit_maps_multi(lib,S,X[None],W,devices=a.ids,dtype=np.float64,topk=1)['tk_tot'][:,:,0,0]
            meta['all_materials_error']=float(abs(train[:,:,15]-base).max())
            assert meta['all_materials_error']<5e-8
            locked=reference[meta['panel']]['primary']
            assert lib.names[int(base[:,0].argmin())]==locked['best_name']
            assert abs(float(base[:,0].min())-locked['best_misfit'])<2e-6
            assert np.allclose(train[:,0],test[:,0]) and np.all(train[:,:,0]==0)
            meta['elapsed']=time.monotonic()-start
            with save.with_suffix('.partial').open('wb') as d:
                np.savez_compressed(d,train=train,test=test,configs=cfg,labels=lib.labels(),
                                    names=np.array(lib.names),meta=json.dumps(meta))
            save.with_suffix('.partial').replace(save)
            print('Saved',save,meta['all_materials_error'],meta['elapsed'],flush=True)
    summarize(a.out,False)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--reference',type=Path)
    p.add_argument('--pilot',action='store_true')
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    a.ids=list(map(int,a.devices.split(',')))
    a.out.mkdir(exist_ok=True,parents=True)
    if a.pilot:pilot(a)
    else:measure(a)
