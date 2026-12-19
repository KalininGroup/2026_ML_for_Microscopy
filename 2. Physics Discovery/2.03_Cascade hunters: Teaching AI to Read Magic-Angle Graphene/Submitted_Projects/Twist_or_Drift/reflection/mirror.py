"""Counterfactual orientation and observation tests for two total spectral functions."""
import sys, json, argparse, os
from pathlib import Path
import numpy as np
from scipy.interpolate import interp1d
R=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(R/p) for p in ('extension','holdout')]
from thermal_analysis import table
from analyze_real import Library, PANELS, load_panel, select, folds, fit_maps_multi, decode
from chreal.engine import Search
from choi import measurements
from contrast_reflection import summarize
NAME=['original','inverted','symmetric']
KEYS=['unstrained','relaxed']
def write(path,d):
    data=json.dumps(d,indent=2,sort_keys=True,allow_nan=False)+'\n'
    if path.exists():assert data==path.read_text(),path
    else:path.write_text(data)

def library(step):
    lib=Library(names=[])
    w=lib.w
    n=int(3.9500001/step)
    grid=np.arange(-n,n+1)*step
    info={}
    for i,k in enumerate(KEYS):
        offset,raw,diagnosis=table('cascade_plot_'+str(i+2),'aw_tot.dat',w)
        occ=offset-12.
        f=interp1d(occ,raw,axis=0)(grid)
        j=f[::-1,::-1].copy()
        s=.5*(f+j)
        assert np.array_equal(grid,-grid[::-1]) and np.array_equal(w,-w[::-1])
        np.testing.assert_array_equal(j[::-1,::-1],f)
        np.testing.assert_array_equal(s[::-1,::-1],s)
        assert np.allclose(j,interp1d(occ,raw[:,::-1],axis=0)(-grid))
        info[k]=dict(grid=diagnosis,range=[float(grid.min()),float(grid.max())],n=len(grid),
            asymmetry=float(np.linalg.norm(j-f)/np.linalg.norm(s)))
        for key,M in zip(NAME,(f,j,s)):
            lib.add(k+'_'+key,grid,w,M,np.zeros_like(M),kind='ct-qmc',mirrored=True)
            np.testing.assert_array_equal(M,lib.items[-1]['Af'])
    return lib,info

def survey():
    for pair in PANELS:yield load_panel(*pair)
    p=measurements()
    p.update(V_mod=1.,key='choi2021natphys/fig4a')
    yield p

def geometry(p,fix):
    b,g,X,v=select(p)
    choi=p['key'].startswith('choi')
    dV=p['dV']*.2 if choi else 2.
    off=np.linspace(-dV,dV,17) if not fix else [0.]
    rel=np.linspace(-.08,.08,17) if not fix else [0.]
    S=Search(b,g,p['V_cnp'],p['dV'],p['T_K'],p['V_mod'],r_cf=(0.,),dVcnp=off,dV_rel=rel)
    W=np.concatenate([folds(abs(v)),folds(v)[1:]])
    assert not np.any(W[1]*W[2])
    return X,v,S,W

def detrend(x,y):
    # Row-major (gate, bias), independent least-squares check using physical units.
    basis=np.stack([np.ones(len(x)),x],axis=-1)
    return y-(basis @ np.linalg.lstsq(basis,y.T,rcond=None)[0]).T

def direct(lib,index,S,cfg):
    a,b,c=(int(z) for z in cfg)
    sig,r=S.variants[a];de,t=S.shifts[c]
    row=lib.rows(index,S.T_K,S.V_mod,sig,r)
    nu=lib.items[index]['nu']
    v=S.nu_cols[b]
    match=np.argmin(abs(nu[:,None]-v),axis=0)
    pred=np.stack([np.interp(S.bias-de-t*nu[j],lib.w,row[j]) for j in np.unique(match)])
    return pred[np.searchsorted(np.unique(match),match)],abs(v)>max(nu)+1.e-10

def cpu(lib,index,S,cfg,target):
    pred,clip=direct(lib,index,S,cfg)
    M=detrend(S.bias,pred)
    truth=detrend(S.bias,target.T)
    cosine=np.sum(M*truth,axis=1)/(np.linalg.norm(M,axis=1)*np.linalg.norm(truth,axis=1))
    return 1-np.clip(cosine,0,1)**2,clip

def settings(S):
    center=len(S.maps)//2
    for i,cfg in enumerate(((1,center,58),(2,5*17+10,8*9+2))):
        assert len(S.shifts)==117
        if not i:assert np.array_equal(S.shifts[cfg[-1]],[0,0])
        yield cfg

def scoring(lib,S,maps,W,dev,items):
    fit=fit_maps_multi(lib,S,np.stack(maps),W,devices=dev,dtype=np.float64,topk=1,items=list(items))
    # The engine returns 64-bit optima but compresses per-column diagnostics to
    # float32. Reconstruct the selected columns independently in float64 on CPU.
    cols=fit['tk_col'][:,:,:,0].astype(np.float64)
    conf=fit['tk_cfg'][:,:,:,0]
    err=verify(lib,S,maps,items,cols,conf)
    avg=(cols*(W/W.sum(1,keepdims=True))[None,:,None,:]).sum(-1)
    assert np.max(abs(avg-fit['tk_tot'][:,:,:,0]))<5e-10
    return cols,conf,err

def verify(lib,S,maps,items,Z,C):
    # A single rounding to float32 on [0,1] contributes at most 2^-25.
    err=0.
    for j,k in enumerate(items):
        for f in range(Z.shape[1]):
            for h,X in enumerate(maps):
                loss,_=cpu(lib,k,S,C[j,f,h],X)
                err=max(err,float(np.max(abs(loss-Z[j,f,h]))))
                Z[j,f,h]=loss
    if err>2.**-25+1e-10:raise ArithmeticError(err)
    return err

def actual(lib,p,dev,fix,maskcheck,folder):
    X,v,S,W=geometry(p,fix)
    items=list(range(len(lib.items)))
    Z,C,err=scoring(lib,S,[X],W,dev,items)
    sanity=[]
    if maskcheck:
        altered=[]
        for f in (1,2):
            A=X.copy();A[:,W[f]==0]=-A[::-1,W[f]==0]
            assert not np.array_equal(X,A) and np.array_equal(A[:,W[f]>0],X[:,W[f]>0])
            altered.append(A)
        Z2,C2,err2=scoring(lib,S,altered,W,dev,items)
        err=max(err,err2)
        for f in (1,2):
            np.testing.assert_array_equal(C[:,f,0],C2[:,f,f-1])
            delta=float(abs(Z[:,f,0]-Z2[:,f,f-1])[:,W[f]>0].max())
            assert delta<1e-10
            sanity.append(delta)
    clipped=np.zeros_like(Z,dtype=bool)
    configs=[]
    for j in items:
        configs.append([decode(S,cfg) for cfg in C[j,:,0]])
        clipped[j,:,0]=abs(S.nu_cols[C[j,:,0,1]])>max(lib.items[j]['nu'])+1e-10
    print(p['key'],len(v),'checked max',err,'mask',sanity,flush=True)
    np.savez_compressed(folder.with_suffix('.npz'),loss=Z[:,:,0],clipped=clipped[:,:,0],folds=W,
        nominal=v,configs=C[:,:,0],names=np.array(lib.names))
    return dict(scan=p['key'],columns=W.sum(1).astype(int).tolist(),cpu_error=err,mask_check=sanity,choices=configs)

def control(lib,p,dev,rng,folder):
    X,v,S,W=geometry(p,False)
    W=W[:3]
    checks=[]
    stats=np.empty((2,2,2,3,3,2))
    for k in (0,1):
        ids=list(range(k*3,k*3+3))
        for i,cfg in enumerate(settings(S)):
            noise=rng.normal(size=X.T.shape)
            sim=[]
            for j in ids:
                truth,_=direct(lib,j,S,cfg)
                rms=np.sqrt(np.mean(detrend(S.bias,truth)**2,axis=1))
                sim.extend([truth.T,(truth+.05*rms[:,None]*noise).T])
            for start in range(0,len(sim),2):
                block=sim[start:start+2]
                z,c,err=scoring(lib,S,block,W,dev,ids)
                checks.append(err)
                for fold,test in ((1,2),(2,1)):
                    stats[k,i,:,start//2,:,fold-1]=np.average(z[:,fold],weights=W[test],axis=-1).T
    np.savez_compressed(folder.with_suffix('.npz'),loss=stats)
    print(p['key'],'controls max',max(checks),flush=True)
    return dict(scan=p['key'],cpu_error=max(checks),config=[list(t) for t in settings(S)])

def main(a):
    dev=list(map(int,a.devices.split(',')))
    folder=a.out;folder.mkdir(parents=True,exist_ok=True)
    if a.stage in ('measured','pilot'):
        result={}
        for tag,step,fix in [('main',.05,False),('fixed',.05,True),('dense',.025,False),('coarse',.1,False)]:
            lib,info=library(step)
            records=[]
            for j,p in enumerate(survey()):
                records.append(actual(lib,p,dev,fix,tag=='main' and j==0,folder/(tag+str(j))))
                if a.stage=='pilot':return
            result[tag]=dict(info=info,rows=records)
        write(folder/'measurements.json',result)
    elif a.stage=='controls':
        lib,info=library(.05)
        rng=np.random.Generator(np.random.PCG64(1570361))
        checks=[control(lib,p,dev,rng,folder/('control'+str(j))) for j,p in enumerate(survey())]
        write(folder/'controls.json',checks)
    else:summarize(folder,False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--stage',choices=['measured','controls','summarize','pilot'],required=True)
    p.add_argument('--devices',default='0,1,2,3')
    main(p.parse_args())
