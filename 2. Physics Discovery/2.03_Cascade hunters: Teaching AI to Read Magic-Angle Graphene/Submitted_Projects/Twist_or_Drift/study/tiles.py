"""Partition a survey into genuinely disjoint pixels. No rerendering within a map."""
from matched_crops import view,poly_basis,Library,Search,write,truth,axes,array_hash
from chreal.engine import fit_maps_multi,nearest_index
from pathlib import Path
import numpy as np
import argparse,json,datetime
from tile_score import summarize
def resolve(lib,k,S,cfg,obs,mask):
    i,m,s=map(int,cfg)
    te,t=S.shifts[s]
    wav,r=S.variants[i]
    rows=lib.rows(k,S.T_K,S.V_mod,wav,r)
    nu=lib.items[k]['nu']
    idx=nearest_index(nu,S.nu_cols[m])[mask]
    P=np.stack([np.interp(S.bias-te-t*nu[j],lib.w,rows[j]) for j in idx])
    basis=np.stack([np.ones(len(S.bias)),S.bias],axis=-1)
    def residual(z):return z-(basis@np.linalg.lstsq(basis,z.T,rcond=None)[0]).T
    X,Y=residual(obs[:,mask].T),residual(P)
    val=(X*Y).sum(1)/np.maximum(1e-300,np.linalg.norm(X,axis=1)*np.linalg.norm(Y,axis=1))
    return float((1-np.clip(val,0,1)**2).mean())

def fixed(x,y,bias,w):
    # Shapes are map by energy by gate. Fit the per-gate nuisance on the actual pixels.
    def unit(cols):
        flat=cols.transpose(0,2,1).reshape(-1,len(bias))
        Q=poly_basis(bias,1)
        z=flat-(flat@Q)@Q.T
        return (z/np.linalg.norm(z,axis=1,keepdims=True)).reshape(len(cols),-1,len(bias))
    A,B=unit(x),unit(y)
    loss=1.-np.clip(np.einsum('ige,jge->ijg',A,B),0.,1.)**2
    return (loss@(w/w.sum(axis=1,keepdims=True)).T).transpose(0,2,1)

def study(a):
    dev=list(map(int,a.devices.split(',')))
    lib=Library();P=lib.labels()
    frames=[];tags=[]
    for mode in ('native','common'):
        group,keys,_=truth('null',lib,a.offgrid,mode)
        frames+=group
        tags+=[mode+'_'+k for k in keys]
    X=np.stack([view(obj,False) for obj in frames])
    raw=json.loads(a.source.read_text())
    assert raw['sha256']==array_hash(X)
    B=np.stack([view(lib.cascade(i),False) for i in range(len(lib))])
    bias,gate=axes('wide')
    assert X.shape==(8,161,65) and B.shape==(86,161,65)
    a.out.mkdir(exist_ok=True,parents=True)
    spec=dict(labels=tags,material=P.tolist(),map_hash=array_hash(X),panels=[])
    for zone in [-1,0,1]:
        shift=[zone] if zone==-1 else [zone+40*i for i in range(4)]
        for j,start in enumerate(shift):
            filename='survey' if zone<0 else f'b{zone}_{j}'
            savefile=a.out/(filename+'.npz')
            ix=np.arange(161) if zone<0 else np.arange(start,start+40)
            V=bias[ix];Y=X[:,ix]
            S=Search(V,gate,0.,9.5,11.6,1.,r_cf=(1.,))
            W=np.ones((1,65)) if zone<0 else np.zeros((8,65))
            if zone>=0:
                for offset in range(2):
                    for i in range(4):W[offset*4+i,offset+16*i:offset+16*(i+1)]=1.
                    assert np.max(W[offset*4:offset*4+4].sum(axis=0))==1.
            item=dict(file=filename,energy=V.tolist(),gates=[gate[m>0].tolist() for m in W])
            tagpath=savefile.with_suffix('.json')
            if not (savefile.exists() and tagpath.exists()):
                res=fit_maps_multi(lib,S,Y,W,devices=dev,dtype=np.float64,topk=1)
                A=res['tk_tot'][:,:,:,0].transpose(2,1,0)
                C=res['tk_cfg'][:,:,:,0,:].transpose(2,1,0,3)
                cond=fixed(Y,B[:,ix],V,W)
                err=0.
                for h,obs in enumerate(Y):
                    for l,weight in enumerate(W):
                        for tab in (A,cond):
                            k=int(tab[h,l].argmin())
                            target=tab[h,l,k]
                            cfg=C[h,l,k] if tab is A else [0,len(S.maps)//2,len(S.shifts)//2]
                            z=resolve(lib,k,S,cfg,obs,weight>0)
                            err=max(err,float(abs(z-target)))
                print(datetime.datetime.now(datetime.timezone.utc).isoformat(),filename,err,flush=True)
                assert err<1e-9,err
                np.savez_compressed(savefile,profiled=A,known=cond)
                tagpath.write_text(json.dumps(dict(max_cpu_error=err,checks=len(Y)*len(W)*2))+'\n')
            item.update(json.loads(tagpath.read_text()))
            spec['panels'].append(item)
    write(a.out/'design.json',spec)
    summarize(a.out,False)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--devices',default='0,1,2,3')
    for k in ('offgrid','source','out'):p.add_argument('--'+k,required=True,type=Path)
    study(p.parse_args())
