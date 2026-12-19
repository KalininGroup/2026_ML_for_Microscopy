"""Measured sideband powers and weighted phase image."""
import numpy as np
from scipy.fft import fft2,ifft2
from .controller import window,demod
FLOOR=(window**2).mean()

def observe(pair):
    """One or several observed pairs. FFT's two spatial axes only."""
    y=pair.astype(float)
    counts=y.mean(axis=(-2,-1))
    assert (pair.dtype.kind=="u" or (np.isfinite(y).all() and (y>=0).all() and (y==np.floor(y)).all())) and (counts>0).all() and y.shape[-3:]==(2,128,128)
    z=ifft2(fft2(y*demod,workers=1)*window,workers=1)
    h=np.maximum(0,4*((z.real**2+z.imag**2).mean((-2,-1))/counts-FLOOR))
    z*=np.exp(-1j*np.angle(z.mean(axis=(-2,-1))))[...,None,None]
    w=np.clip(np.sqrt(h/counts),.002,.65)
    return np.concatenate((h,counts),axis=-1),z*w[...,None,None]


def image(W):
    p=np.unwrap(np.unwrap(np.angle(W[0]*W[1].conj()),axis=0),axis=1)
    p-=p.mean()
    assert np.isfinite(p).all()
    return p
