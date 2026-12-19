"""Portable subset of a locked estimator comparison. No labels, process IDs or fitting."""
import numpy as np
from scipy.fft import fft2, ifft2

import observation as opt
import local_phase as port
import controls

PATHS=('raw','aligned')
SELECTED=('pool','global','local','elliptic5','template5','multiscale4')
CANDIDATES=('ridge','wiener','hard',*controls.NAMES)
# Selected values agree across both paths for these three controls.
ALPHA={'elliptic5':1.0,'template5':1.0,'multiscale4':.8}
NAMES=tuple(f'{path}_{name}' for path in PATHS for name in SELECTED)
BATCH=20


def aligned_prefixes(raw):
    """Per-arm global phase alignment and visibility weighting on 16 registered pairs."""
    v=raw.astype('float64')
    z=ifft2(fft2(v*opt.demod,workers=1)*opt.window,workers=1)
    c=v.mean((-2,-1))
    h=np.maximum(0,4*((z.real**2+z.imag**2).mean((-2,-1))/c-opt.K2))
    z*=np.exp(-1j*np.angle(z.mean((-2,-1))))[...,None,None]
    w=np.sqrt(h/c).clip(.002,.65)
    weighted=w[...,None,None]*z
    estimates=np.cumsum(weighted,axis=0)[opt.prefix-1]
    noise=np.cumsum(w*w*c,axis=0)[opt.prefix-1]
    ref=estimates[-1,1]
    series=np.stack([estimates[:,0],np.broadcast_to(ref,estimates[:,0].shape)],axis=1)
    phase=opt.phase(series)
    power=(abs(estimates)**2).mean((-2,-1))
    amplitude=np.sqrt(np.maximum(power-opt.K2*noise,1.e-5))
    v=noise[:,0]
    a=amplitude[:,0]
    # Account for shared counts in the prefix and complete stack.
    sigma=(opt.K2*.5*(v[:-1]*(1/a[:-1]-1/a[-1])**2+(v[-1]-v[:-1])/a[-1]**2))**.5
    return phase,np.maximum(sigma,.0002)


def make_inputs(raw,paths=PATHS):
    """Noiseless or integer-valued synthetic observations in a fixed 16-pair acquisition."""
    if (not isinstance(raw,np.ndarray) or np.ma.isMaskedArray(raw)
            or raw.ndim!=5 or raw.dtype!=np.uint16 or raw.shape[1:]!=(16,2,128,128)
            or not 1<=len(raw)<=BATCH):
        raise ValueError('Use an ordinary batch of one to twenty chronological uint16 stacks.')
    if paths not in (PATHS,('aligned',),('raw',)):
        raise ValueError('Use one named path or both.')
    if raw.max()>=65535 or (raw.mean((-2,-1))<=0).any():
        raise ValueError('Invalid mean or upper-limit count.')
    result={}
    if 'raw' in paths:
        grouped=port.group_pairs(raw)
        p,d,_,x=port.observe(grouped)
        result['raw']=(p[:,4],d,x)
    if 'aligned' in paths:
        seq,sigma=[np.stack(arr) for arr in zip(*(aligned_prefixes(r) for r in raw))]
        delta=opt.pool(seq[:,:4]-seq[:,4:]).astype('f4')
        t=sigma[:,:,None,None].astype('f4')
        z=delta/t
        energy=port._window_mean(z*z)
        features=np.concatenate([z,np.log1p(energy),np.broadcast_to(np.log(t/.03),delta.shape)],axis=1)
        result['aligned']=(seq[:,4].astype('f4'),delta,features)
    if not all(np.isfinite(a).all() for values in result.values() for a in values):
        raise ArithmeticError('Invalid temporal observations.')
    return result


def estimate(inputs, weights):
    """Full-field estimates from both observation paths. No truth-based choice or switch."""
    out={}
    if tuple(inputs) not in (PATHS,('aligned',),('raw',)):
        raise ValueError('Unexpected observation path.')
    for path in inputs:
        pool,delta,features=inputs[path]
        global32,local32=port.infer(delta,features,weights)
        neural=pool[:,None]+port.project(np.stack([global32,local32],axis=1))
        out[path+'_pool']=pool
        out[path+'_global']=neural[:,0]
        out[path+'_local']=neural[:,1]
        adjustments=controls.predict(delta,features)
        # Keep the historical batch shape for one shared zero-DC projector. Rows for
        # methods outside this subset cannot interact with any included method.
        grid=np.zeros((len(pool),len(CANDIDATES),32,32),dtype='f4')
        for name in ALPHA:
            grid[:,CANDIDATES.index(name)]=adjustments[name]
        residual=port.project(grid).astype('f8')
        for name,scale in ALPHA.items():
            out[path+'_'+name]=pool+residual[:,CANDIDATES.index(name)]*scale
    if tuple(out)!=tuple(p+'_'+a for p in inputs for a in SELECTED) or not all(np.isfinite(v).all() for v in out.values()):
        raise ArithmeticError('Unexpected method order or nonfinite estimate.')
    return out


def predict_one(raw,weights,paths=PATHS):
    """Evaluate one stack, preserving the study's numerical projection dimensions."""
    if not isinstance(raw,np.ndarray) or np.ma.isMaskedArray(raw):
        raise ValueError('Expect a dense array.')
    features=make_inputs(raw[None],paths)
    # Repeated features are a computational layout only. One attempt, one result.
    padded={p:tuple(np.repeat(x,BATCH,axis=0) for x in f) for p,f in features.items()}
    result=estimate(padded,weights)
    return {name:x[0].copy() for name,x in result.items()}
