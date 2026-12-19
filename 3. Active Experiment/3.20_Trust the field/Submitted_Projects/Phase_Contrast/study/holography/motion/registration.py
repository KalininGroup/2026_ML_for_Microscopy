"""One periodic step fit from measured prefix phases. No source labels or clean map enter."""
from itertools import product
import numpy as np
from scipy.fft import fft2, ifft2

freq=np.fft.fftfreq(128)*128
ky,kx=np.meshgrid(freq,freq,indexing="ij")
radius=np.hypot(ky,kx)
passband=(radius<=4)&((kx>0)|((kx==0)&(ky>0)))
assert passband.sum()==24
aperture=.5+.5*np.cos(np.pi*np.clip((radius-4)/4,0,1))
k2=np.mean(aperture**2)
deltas=np.array([s for s in product(range(-6,7),repeat=2) if s!=(0,0)],int)
# If later fields equal roll(S,d), the inverse translation is exp(+i 2pi k*d/128).
undo=np.exp((2j*np.pi/128)*(deltas[:,0,None]*ky[passband]+deltas[:,1,None]*kx[passband]))-1
ends=np.array([2,4,8,16])
times=np.arange(2,13)
fraction=((ends[None,:]-times[:,None])/np.diff(np.r_[0,ends])).clip(0,1)


def register(p,logs):
    n=len(p)
    variance=np.median((.025*np.exp(logs.astype(float)))**2,axis=(-2,-1))
    info=variance[:,-1:]/variance
    w=np.diff(info,axis=1,prepend=0)
    clips=(w<.01).sum(axis=1)
    w=w.clip(.01)
    w/=w.sum(axis=1,keepdims=True)
    cum=w.cumsum(axis=1)
    # Fourier domain of phase, no new measurement filter.
    p=p.astype(np.float64)
    ft=fft2(p,axes=(-2,-1),norm="ortho",workers=1)
    z=ft[:,:,passband]
    dz=np.diff(cum[:,:,None]*z,axis=1,prepend=0)
    base=z[:,-1]
    residual0=2*(abs(dz/w[:,:,None]-base[:,None])**2*w[:,:,None]).sum(axis=(1,2))
    if np.max(abs(dz.sum(axis=1)-base))>=1.e-9:raise ValueError("Invalid increment sum")
    at_zero=(abs(base)**2).sum(axis=1)
    best=np.full(n,-np.inf)
    it=np.zeros(n,int)
    idxy=np.zeros(n,int)
    for j,q in enumerate(fraction):
        blended=(dz*q[None,:,None]).sum(axis=1)
        r=(w*(q*(1-q))).sum(axis=1)
        norm=1+2*r[:,None,None]*undo.real[None]
        if np.min(norm)<=0:raise ValueError("Invalid registration denominator")
        gram=base[:,None,:]+undo[None]*blended[:,None,:]
        improved=2*((abs(gram)**2/norm).sum(axis=-1)-at_zero[:,None])
        pick=improved.argmax(1)
        gain=improved[np.arange(n),pick]
        better=gain>best
        it[better]=j
        idxy[better]=pick[better]
        best=np.maximum(best,gain)
    if not np.all(best<=residual0+1.e-8):raise ValueError("Invalid residual improvement")
    t=times[it]
    displacement=deltas[idxy]
    q=fraction[it]
    r=(w*q*(1-q)).sum(axis=1)
    # Weighted sum of disjoint blocks with post-move fractions, by telescoping.
    coeff=cum*(q-np.column_stack([q[:,1:],np.zeros(n)]))
    Q=(ft*coeff[:,:,None,None]).sum(axis=1)
    # Exact phase factors of circular shifts on the full 128x128 grid.
    r0=np.exp((2j*np.pi/128)*displacement[:,:,None]*freq)
    u=r0[:,0,:,None]*r0[:,1,None,:]-1
    numerator=ft[:,-1]+u*Q
    denom=1+2*r[:,None,None]*u.real
    if denom.min()<=0:raise ValueError("Invalid denominator")
    avg=ifft2(numerator,norm="ortho",workers=1)
    if np.max(abs(avg.imag))>=1e-8:raise ValueError("Invalid complex residual")
    # No added recentering or crop. DC equals the input gauge.
    if np.max(abs((avg.real-p[:,-1]).mean((-2,-1))))>=1.e-10:raise ValueError("Phase centering changed")
    return dict(avg=avg.real.astype("f4"),
                time=t,dy=displacement[:,0],dx=displacement[:,1],
                improvement=best*k2/variance[:,-1],explained=best/np.maximum(1.e-14,residual0),
                clips=clips,min_denom=denom.min((-2,-1)))


