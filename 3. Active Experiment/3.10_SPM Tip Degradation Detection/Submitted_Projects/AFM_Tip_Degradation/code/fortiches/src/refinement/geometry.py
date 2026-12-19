import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.fft import rfft2,irfft2,next_fast_len

def overlap(z,dy,dx):
    n,m=z.shape
    return (slice(max(0,-dy),min(n,n-dy)),slice(max(0,-dx),min(m,m-dx))), (slice(max(0,dy),min(n,n+dy)),slice(max(0,dx),min(m,m+dx)))

def estimate(level,t,pitch):
    if pitch not in (1,5) or level.shape!=(1024,1024) or not np.isfinite(level).all() or not 0<=t<1024:raise ValueError('invalid scan')
    z=level[t:]
    if len(z)<96:return None
    h=z-gaussian_filter(z,2.)
    shape=(next_fast_len(len(z)+48),1080)
    power=abs(rfft2(h,s=shape))**2
    ac=irfft2(power/(power+np.median(power)+1e-8)**.85,s=shape)
    k=np.arange(-45,46)
    center=ac[np.ix_(k,k)]/max(ac[0,0],1e-8)
    detail=center-gaussian_filter(center,1.5)
    y,x=np.meshgrid(k,k,indexing='ij')
    valid=(np.hypot(y,x)>=max(2,5/pitch-.75))&(np.hypot(y,x)<=40/pitch+.75)
    i,j=np.unravel_index(np.argmax(np.where(valid,detail,-np.inf)),detail.shape)
    dy,dx=int(k[i]),int(k[j])
    r,s=overlap(z,dy,dx)
    a=gaussian_filter(z,.65)
    diff=a[r]-a[s]
    u,v=np.quantile(diff,[.0002,.9998])
    if -u<v:
        dy,dx=-dy,-dx
        u,v=-v,-u
    return (dy,dx,float(np.clip(v,0,3)),float(detail[i,j]),float(-u-v))

def correct(base,t,shift):
    if shift is None:return base
    dy,dx,dz=shift[:3]
    z=base[t:]
    r,s=overlap(z,dy,dx)
    out=base.copy()
    out[t:][r]=np.minimum(z[r],z[s]+dz)
    return out

def gated(level,t,pitch):
    shift=estimate(level,t,pitch)
    if shift is None or shift[3]<.015:return None
    z=level[t:]
    if z.std()<1 or np.mean(((z-z.mean())/z.std())**3)<1:return None
    return shift
