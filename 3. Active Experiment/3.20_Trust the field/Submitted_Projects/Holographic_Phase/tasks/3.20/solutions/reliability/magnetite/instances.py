"""Shared reconstruction. Input is a 193 square centered sideband for each exposure."""
import numpy as np
N=193
Y,X=np.meshgrid(np.arange(N)-96,np.arange(N)-96,indexing='ij')
AP=(1+np.cos(np.pi*np.minimum(np.hypot(Y,X)/64,1)))/2
ROI=np.s_[39:154,39:154]
def waves(crops,shifts=None):
    spec=crops*AP
    if shifts is not None:
        s=np.asarray(shifts,float)
        if s.shape!=(len(crops),2) or not np.isfinite(s).all() or abs(s).max()>2:
            raise ValueError('invalid translations')
        spec*=np.exp((-2j*np.pi/N)*(s[:,0,None,None]*Y+s[:,1,None,None]*X))
    return np.fft.ifft2(np.fft.ifftshift(spec,axes=(-2,-1)))

def aligned(w):
    a=w[0]
    for _ in range(3):
        q=(w*a.conj())[:,39:154,39:154].sum((1,2))
        u=w*np.exp(-1j*np.angle(q)[:,None,None])
        a=u.mean(0)
    return a,u

def phase_delta(a,b):
    z=a*b.conj()
    z=z/np.maximum(abs(z),1e-30)
    return np.angle(z*z.mean().conj())

def joint(d,i,s):
    obj=aligned(waves(d['obj'][i],s))[0]
    ref=aligned(waves(d['ref'][i]))[0]
    return (obj*ref.conj())[ROI]
