"""Generate paired training arms or a held-out, two-renderer stress panel.

The training and inference code never receives the actual measured intensities.
Render with the public forward operator, including the seven-node quadrature.
All writing is restartable in small, digest-checked blocks.
"""
from pathlib import Path
import sys, argparse, hashlib, json, os, time
from functools import lru_cache
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
for r in (ROOT,ROOT.parent):
    for sub in ('src','study'):
        if (r/sub).exists():
            sys.path.insert(0,str(r/sub))
from continuous import audit_extent, render_rows
from cascade_hunters.forward import Grid, nuisance_off, make_pseudo
from cascade_hunters._pseudoexp import TheoryCascade
from chreal.panels import PANELS, load_panel
from chreal.library import Library
from chreal.realfit import select

SEED={'train':964361,'dev':964362,'test':964363,'physics':964364}
TRAIN_N=128
ACTUAL=['plain','randomized']
STRESS=['unaltered','smooth','outer']
DEV=['unaltered','width','asymmetry','gate','weight','mixture']
RENDERERS=['nearest','linear']

def digest(b):
    return hashlib.sha256(b).hexdigest()


def save(path,Y):
    tmp=path.with_suffix('.partial')
    with tmp.open('wb') as f:
        if isinstance(Y,np.ndarray):
            np.save(f,Y,allow_pickle=False)
        else:
            f.write((json.dumps(Y,sort_keys=True,allow_nan=False)+'\n').encode())
    tmp.replace(path)


@lru_cache(maxsize=3)
def geometry(fov):
    p=load_panel(*PANELS[fov])
    bias,gate,_,nu=select(p)
    # Never pass measured pixel values to a simulation or a network.
    return {k:p[k] for k in ('T_K','V_mod','V_cnp','dV','key')},Grid(bias,gate),nu


def instrument(p, rng, level):
    q=nuisance_off()
    sg=lambda:rng.choice([-1.,1.])
    q.update(V_cnp=p['V_cnp']+rng.uniform(-1,1),dV_per_nu=p['dV']*(1+rng.uniform(-.04,.04)),
        dE0=rng.uniform(-1.5,1.5), gamma_tip=rng.uniform(-.5,.5), T_exp=p['T_K'], V_mod=p['V_mod'],
        sigma_E=rng.uniform(0,2),sigma_nu=rng.uniform(0,.03),r_cf=rng.uniform(0,.3),
        kappa=sg()*.15*rng.uniform(.7,1.3),c1=sg()*1.e-3*rng.uniform(.7,1.3),
        c2=sg()*5.e-6*rng.uniform(.7,1.3),p_glitch=.02,current_noise=.005,
        noise_white=.035*level,noise_floor=.012*level,noise_pink=.01*level,col_jitter=.05*level)
    return q


def damage(cas, arm, rng):
    if arm in ('plain','unaltered'):
        return cas
    w,nu=cas.w,cas.nu
    n=nu[:,None]
    E=w[None,:]
    if arm=='randomized':
        arm=rng.choice(['plain','width','asymmetry','gate','weight','mixture'],
                       p=[.15,.12,.12,.12,.09,.40])
        if arm=='plain':
            return cas
    if arm in DEV[1:]:
        # A family changes a single effect. Mixtures vary all four jointly.
        aug=arm=='mixture'
        stretch=rng.uniform(.72,1.4) if aug or arm=='width' else 1.
        asym=rng.uniform(-.36,.36) if aug or arm=='asymmetry' else 0.
        warp=rng.uniform(-.124,.124) if aug or arm=='gate' else 0.
        ratio=rng.uniform(-.72,3.8) if aug or arm=='weight' else 0.
        width=stretch*(1+asym*np.sign(n))
        query=E/width
        jac=1./width
        weight=1.+ratio*np.minimum(np.abs(E)/30.,1.)
        support=nu+warp*np.sin(2.*np.pi*nu)
    elif arm=='smooth':
        # No step at neutrality. The change to spectral weight is odd in energy.
        phase=rng.uniform(-np.pi,np.pi)
        width=rng.uniform(.78,1.22)*(1.+.20*np.sin(1.31*n+phase))
        query=E/width
        jac=1./width
        weight=1.+rng.choice([-1,1])*.60*np.tanh(E/18.)*np.cos(n*.67+phase)
        support=nu
    elif arm=='outer':
        phase=rng.uniform(-np.pi,np.pi)
        # Monotone nonlinear energy map. Jacobian keeps area before truncation.
        x=E-1.6*np.sin(n*1.17+phase)
        y=x/23.
        amount=rng.uniform(.22,.54)
        query=x*(1.+amount*y**2/(1.+y**2))
        jac=1.+amount*y**2*(3.+y**2)/(1.+y**2)**2
        weight=1.
        support=nu+.115*np.sin(nu*2.35+phase)+.045*np.sin(nu*4.73-phase)
    else:
        raise ValueError(arm)
    assert np.all(np.diff(support)>0.) and np.min(weight)>0. and np.min(jac)>0.
    def remap(X):
        return np.stack([np.interp(x,w,row,left=0.,right=0.) for x,row in zip(query,X)])*jac*weight
    return TheoryCascade(w,support,remap(cas.Af),remap(cas.Ac),{})


def draw(cas, fov, key, rep, stage, arm, renderer):
    base=[SEED[stage],int(fov),int(key),int(rep)]
    p,grid,_=geometry(fov)
    q=instrument(p,np.random.default_rng(base+[0]),1+rep%2)
    modified=damage(cas,arm,np.random.default_rng(base+[1]))
    ext=audit_extent(modified,q,grid.gate)
    if renderer=='linear':
        modified,q=render_rows(modified,q,grid.gate)
    with np.errstate(over='ignore'):
        sample=make_pseudo(modified,q,grid,np.random.default_rng(base+[2]),max_nu_gap=.3,clip_gate=False)
    A=sample['didv'].astype(np.float32)
    assert np.isfinite(A).all()
    return A,ext


def block(root, stage, fov, rep, lib):
    folder=root/stage/('fov%d'%fov)
    folder.mkdir(exist_ok=True,parents=True)
    tag=folder/('r%03d'%rep)
    meta=tag.with_suffix('.json')
    data=tag.with_suffix('.npy')
    arms={'train':ACTUAL,'dev':DEV,'test':STRESS,'physics':['unaltered']}[stage]
    renderers=['nearest'] if stage=='train' else RENDERERS
    plan=[(k,arm,method) for k in range(len(lib)) for arm in arms for method in renderers]
    if meta.exists():
        info=json.loads(meta.read_text())
        assert info['sha256']==digest(data.read_bytes()) and info['seed']==SEED[stage]
        assert info['jobs']==[list(x) for x in plan]
        return
    matrices=[];extent=[]
    for k,arm,method in plan:
        A,ext=draw(lib.cascade(k),fov,k,rep,stage,arm,method)
        matrices.append(A);extent.append(ext)
    X=np.stack(matrices)
    save(data,X)
    save(meta,dict(fov=fov,stage=stage,rep=rep,seed=SEED[stage],jobs=plan,
         shape=list(X.shape),extent=extent,sha256=digest(data.read_bytes()),columns=['template','arm','renderer']))
    return len(X)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--root',type=Path,required=True)
    p.add_argument('--stage',choices=['train','dev','test'],required=True)
    p.add_argument('--fov',type=int,nargs='+',choices=[0,3],default=[0,3])
    p.add_argument('--range',type=int,nargs=2)
    a=p.parse_args()
    count={'train':TRAIN_N,'dev':2,'test':4}[a.stage]
    first,last=a.range if a.range else (0,count)
    assert 0<=first<last<=count
    lib=Library();assert len(lib)==86
    t=time.perf_counter()
    for r in range(first,last):
        for fov in a.fov:
            n=block(a.root,a.stage,fov,r,lib)
            if n:
                print(a.stage,r,fov,n,round(time.perf_counter()-t,1),flush=True)


if __name__=='__main__':
    main()
