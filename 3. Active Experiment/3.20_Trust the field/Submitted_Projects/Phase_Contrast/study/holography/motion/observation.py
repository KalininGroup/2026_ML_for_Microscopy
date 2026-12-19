"""Fixed 16-pair demodulation and temporal features from the released simulator study."""
import numpy as np
from scipy.fft import fft2,ifft2

prefix=np.array([1,2,4,8,16])
rows,cols=np.indices((128,128));x=cols*2*np.pi/128;y=rows*2*np.pi/128
carrier=28*x
freq=np.fft.fftfreq(128)*128
radius=np.hypot(freq[:,None],freq[None,:])
window=.5+.5*np.cos(np.pi*np.clip((radius-4)/4,0,1))
demod=np.exp(-1j*carrier)
K2=np.mean(window**2)

def phase(wave):
    angle=np.angle(wave[...,0,:,:]*wave[...,1,:,:].conj())
    z=np.unwrap(np.unwrap(angle,axis=-2),axis=-1)
    return z-z.mean(axis=(-2,-1),keepdims=True)

def pool(a,n=4):
    return a.reshape(*a.shape[:-2],128//n,n,128//n,n).mean((-1,-3))
def observe(raw):
    r=raw.astype('float64')
    z=ifft2(fft2(r*demod,workers=1)*window,workers=1)
    c=r.mean((-2,-1))
    h=np.maximum(0,4*((z.real**2+z.imag**2).mean((-2,-1))/c-K2))
    z*=np.exp(-1j*np.angle(z.mean((-2,-1))))[...,None,None]
    w=np.sqrt(h/c).clip(.002,.65)
    wf=w[...,None,None]*z
    estimates=np.cumsum(wf,axis=0)[prefix-1]
    p=phase(estimates)
    noise=np.cumsum(w*w*c,axis=0)[prefix-1]
    sd=np.sqrt((K2*noise[...,None,None]/(2*np.maximum(abs(estimates)**2,1.e-10))).sum(1))
    info=2/(1/np.maximum((w*np.sqrt(c*h)).sum(0)**2/np.maximum(noise[-1],1.e-14),1.e-12)).sum()
    increments=phase(wf.reshape(4,4,2,128,128).sum(1))
    diff=np.concatenate((p[:-1]-p[-1],increments[1:]-p[-1]),axis=0)
    features=np.concatenate([pool(diff)/.05,np.log(np.clip(pool(sd),.0001,1)/.025)],axis=0)
    return p,features,info,c.sum(0)
