import numpy as np
from scipy.fft import rfft2,irfft2
from scipy.ndimage import gaussian_filter,maximum_filter
from functools import lru_cache

@lru_cache
def shifts(pitch):
    if pitch not in (1,5):raise ValueError('unsupported pitch')
    y,x=np.mgrid[-44:45,-44:45]
    r=np.hypot(y,x)
    return (r>=max(2,5/pitch-.75))&(r<=40/pitch+.75)

def describe(z,pitch):
    if z.shape!=(128,1024) or not np.isfinite(z).all():raise ValueError('invalid strip')
    h=z.astype('f')
    h-=np.median(h,axis=1,keepdims=True)
    s=gaussian_filter(h,.65 if pitch==5 else 1.15)
    low=gaussian_filter(h,3.0 if pitch==5 else 6.)
    g=s-low
    k=np.arange(-44,45)
    def ft(x):return rfft2(x,s=(192,1024))
    def crop(v):return irfft2(v)[np.ix_(k,k)]
    q=np.quantile(g,[.01,.5,.95,.99,.999])
    peak=np.maximum(g-q[3],0)
    weak=np.minimum(g,max(q[2],.01))
    fv=ft(g)
    power=abs(fv)**2
    reg=np.median(power)+1e-8
    ac=crop(power/(power+reg)**.82)
    ac/=max(ac[44,44],1e-8)
    def cc(u,v):
        b=crop(ft(u).conj()*ft(v))
        return b/(np.linalg.norm(u)*np.linalg.norm(v)+1e-8)
    maps=[ac,cc(peak,weak),cc(peak,g),cc(peak,peak),cc(g,g)]
    maps.append(maps[1]-maps[1][::-1,::-1])
    maps.append(maps[2]-maps[2][::-1,::-1])
    return np.stack(maps),np.r_[pitch,q,s.std(),g.std(),h.std(),g.max(),g.min()]

def features(prev,cur,pitch):
    ref,a=prev
    now,b=cur
    mask=shifts(pitch)
    x=np.concatenate([now,ref,now-ref])
    detail=x-gaussian_filter(x,(0,1.35,1.35))
    vals=np.concatenate([x,detail])[:,mask]
    f=[a,b,b-a,vals.max(1),vals.min(1),vals.std(1)]
    for j in (0,1,2,5,6,14,15,16,19,20):
        peak=(detail[j]==maximum_filter(detail[j],size=5))&mask
        if not peak.any():peak=mask
        v=detail[j][peak]
        m=np.argmax(v)
        f.extend([x[:,peak][:,m],detail[:,peak][:,m],np.array([np.sort(v)[-2] if len(v)>1 else 0,v[m]])])
    return np.concatenate(f).astype('f')
