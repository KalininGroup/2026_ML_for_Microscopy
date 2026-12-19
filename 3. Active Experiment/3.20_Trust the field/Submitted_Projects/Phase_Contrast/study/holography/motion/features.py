"""Observed features in the original order used by the adaptive upper-tail ranker."""
import numpy as np
from scipy.ndimage import gaussian_filter
from . import local

def pool_tiles(a):
    return a[...,2:30,2:30].reshape(*a.shape[:-2],7,4,7,4).swapaxes(-2,-3).reshape(*a.shape[:-2],49,16)

def physical(d):
    p,f,h=[d[k] for k in ('readouts','features','info')]
    phase,x,reg,loc,route=local._fit(p,f,h)
    sd=.025*np.exp(np.clip(pool_tiles(f[:,11]).max(-1),-5,4))
    s=gaussian_filter(f[:,:4],(0,0,1.75,1.75),mode='wrap')
    residual=np.abs(pool_tiles(s)).max(-1)*.05
    m=sd+.25*residual[:,0]+.5*residual[:,1:].max(1)-sd
    amp=np.abs(loc['amplitude'])[:,None]
    shape=np.exp(-.5*x[:,:,-4]**2)
    hazard=sd*(1+shape*(.5+1.5*loc['first'][:,None]))+.12*m+.04*amp*shape
    return dict(**d,p=phase,hazard=hazard),dict(local=loc['phase'],rigid=reg['avg']),np.maximum(loc['step_gain'],loc['ramp_gain'])

def tiles(x, trim=8):
    edge = 2*trim
    return x[...,trim:-trim,trim:-trim].reshape(*x.shape[:-2],7,edge,7,edge).swapaxes(-2,-3).reshape(*x.shape[:-2],49,edge**2)


def terms(d):
    assert set(d)=={'readouts','features','info','p','hazard'}
    p,read,f,h,info = (d[key] for key in ('p','readouts','features','hazard','info'))
    n=len(info)
    assert read.shape==(n,5,128,128) and p.shape==(n,128,128)
    assert f.shape==(n,12,32,32) and h.shape==(n,49) and info.shape==(n,)
    assert (info>0).all() and all(np.isfinite(v).all() for v in d.values())
    sd=.025*np.exp(np.clip(tiles(f[:,11],2).max(-1),-5,4))
    first=.025*np.exp(np.clip(tiles(f[:,7],2).max(-1),-5,4))
    # Compare the first observed pair to the first two, with the temporal gain restored.
    delta = .100*(f[:,0]-f[:,1])
    first2 = abs(tiles(gaussian_filter(delta,(0,1.5,1.5),mode='wrap'),2)).max(-1)
    # The high-count corrected map can still miss a rapid early transient.
    diff = (read[:,:4]-p[:,None]).reshape(n,4,32,4,32,4).mean(axis=(3,5))
    smooth = gaussian_filter(diff,(0,0,1.5,1.5),mode='wrap')
    s = tiles(smooth,2)
    env = abs(s).max(-1)
    shot = tiles(f[:,7:],2).mean(-1)
    local = tiles(f[:,:7],2)
    b = tiles(p-read[:,-1])
    gy,gx=np.gradient(p,axis=(-2,-1))
    coord = np.abs(np.arange(7)-3.)
    x = np.broadcast_to(np.tile(coord,7),(n,49))
    y = np.broadcast_to(np.repeat(coord,7),(n,49))
    analytic = np.stack([sd,h,sd+.35*first2,
                         sd+.20*env[:,0]+.40*env[:,1:].max(1)],axis=1)
    extras=np.stack([first, first2/first, abs(b).max(-1), abs(b.mean(-1)), b.std(-1),
                     tiles(abs(gx)).max(-1),tiles(abs(gy)).max(-1), x,y,
                     np.broadcast_to(np.log(info[:,None]),(n,49))],axis=1)
    z=np.concatenate([analytic,extras,shot,env,abs(s.mean(-1)),abs(local).max(-1),
                      abs(local.mean(-1)),local.std(-1)],axis=1)
    global_features = np.broadcast_to(z[:,:8].max(2,keepdims=True),(n,8,49))
    out=np.concatenate([z,global_features],axis=1).transpose(0,2,1).astype('f4')
    assert np.isfinite(out).all()
    return analytic,out
