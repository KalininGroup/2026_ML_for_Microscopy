"""Physical controls for temporal phase differences, using only four observed prefix discrepancies.

All coordinates in fractions of the field, all intensities absent. Return corrections on the same
32x32 grid as the neural gate, before the caller's common aperture-preserving projection.
No random draws, learned parameters, state updates, device calls or filesystem access.
"""
from __future__ import annotations
import numpy as np
from scipy.fft import fft2, ifft2
from scipy.ndimage import gaussian_filter

NAMES = ('multiscale4','multiscale5','template4','template5','elliptic4','elliptic5')
RAD = 2*np.pi
H = 32
# Work on one member of each conjugate pair. DC has already been removed.
_KY, _KX = np.meshgrid(np.fft.fftfreq(H)*H, np.fft.fftfreq(H)*H, indexing='ij')
_R = np.hypot(_KY,_KX)
_MASK = ((_KX > 0) | ((_KX == 0) & (_KY > 0))) & (_R < 8)
Y, X, R = _KY[_MASK], _KX[_MASK], _R[_MASK]
_IDX = np.flatnonzero(_MASK)
W = .5+.5*np.cos(np.pi*np.clip((R-4)/4,0.,1.))
BOX = (np.sinc(X/32)/np.sinc(X/128))*(np.sinc(Y/32)/np.sinc(Y/128))
# P includes DC, because that mode contributed to the input nominal shot scale.
P = 1.+2.*np.dot(W,W)
TRANSFER = W*BOX
REG = np.sqrt(TRANSFER**2+.12**2)
WHITEN = np.sqrt(2*P)/REG
SOURCE = WHITEN*TRANSFER
# Unit real/imaginary standard deviation in the ideal high signal, uniform shot limit.
# Regularization reduces the variance of each quadrature by the factor below.
VAR = (TRANSFER/REG)**2
# Fourier coefficients of symmetric periodic Gaussian kernels. Four scale/angle choices
# supplement the axis-aligned bank; directions are re-estimated by discrete selection.
def _catalog():
    simple=[(a,b,0.) for a in (.036,.059,.090,.134) for b in (.036,.059,.090,.134)]
    rotated=[(a,b,u) for a,b in ((.038,.088),(.065,.14)) for u in (-np.pi/4,np.pi/4)]
    p=np.array(simple+rotated)
    sx,sy,theta=p.T
    u,v=_rotate(theta)
    shape=np.exp(-.5*RAD**2*((sx[:,None]*u)**2+(sy[:,None]*v)**2))
    mat=SOURCE*shape
    scale=np.sqrt(np.sum(mat**2*VAR,axis=1,keepdims=True))
    return p,mat/scale


def _rotate(theta):
    c=np.cos(theta)[:,None]
    s=np.sin(theta)[:,None]
    return c*X+s*Y,-s*X+c*Y


_PARAMS,MATCH=_catalog()
# Do not supply the true type or any change parameters. This model-informed dictionary
# deliberately knows the three possible, normalized temporal profiles ahead of time.
def _library():
    signals=np.array([[0,1,1,1,1],[0,.18,.47,.79,1.],[0,0,.34,.83,1.]])
    w=np.array([1.,1.,2.,4.,8.])
    prefix=np.cumsum(signals*w,axis=1)/np.cumsum(w)
    return np.diff(prefix,axis=1)/prefix[:,-1:]


_PROFILE=_library()
_IDEAL=np.array([.5,.25,.125,.0625])
# Precomputed nominal chi^2_4 upper quantiles at two-sided Gaussian 4, 5 sigma tails.
# These refer to one fixed template, before maximizing, and are not confidence guarantees.
def _chi_threshold(z):
    from math import erfc,exp,sqrt
    target=erfc(z/sqrt(2))
    a,b=0.,120.
    for _ in range(64):
        q=(a+b)*.5
        if (1+q*.5)*exp(-q*.5)>target: a=q
        else: b=q
    return .5*(a+b)


_CHI=tuple(_chi_threshold(z) for z in (4.,5.))


def _expand(coef):
    """Real part of a one-sided inverse Fourier sum without conjugate doubling."""
    shape=(*coef.shape[:-1],H,H)
    grid=np.zeros((*coef.shape[:-1],H*H),dtype=coef.dtype)
    grid[...,_IDX]=coef
    return ifft2(grid.reshape(shape),norm='forward',workers=1,overwrite_x=True).real


def _whiten(delta,features):
    # Var(D_i - D_{i+1}) = Var(D_i) - Var(D_{i+1}).
    reported=.03*np.exp(features[:,8:12,0,0].astype('f8'))
    if not np.isfinite(reported).all() or not ((reported>0)&(reported<100)).all():
        raise ValueError('log shot scales outside the finite physical range')
    v=reported**2
    nominal=v[:,0:1]*(_IDEAL/_IDEAL.sum())
    gap=v-np.concatenate((v[:,1:],np.zeros_like(v[:,:1])),axis=1)
    # If a supplied covariance violates nested monotonicity, use the equal-depth model.
    var=np.where((gap<.01*nominal).any(axis=1,keepdims=True),nominal,gap)
    sd=np.sqrt(var)
    inc=delta.copy()
    inc[:,:-1]-=delta[:,1:]
    spec=fft2(inc,axes=(-2,-1),norm='forward',workers=1).reshape(len(inc),4,-1)[:,:,_IDX]
    z=spec/ sd[:,:,None] * WHITEN
    return inc,sd,z


def _local(inc,sd,z):
    # Matched local innovation tests. Spatial variance is computed on the original
    # filtered noise spectrum, not from a fictitious count of independent pixels.
    scales=np.array([.55,1.3,2.3,3.7])[:,None]/H
    f=np.exp(-.5*RAD**2*(scales*R)**2)*TRANSFER
    f=f/np.sqrt(np.sum(f**2,axis=1,keepdims=True))
    signed=_expand(z[:,:,None,:]*(REG/TRANSFER*f)[None,None,:,:])
    power=np.sum(signed**2,axis=1)
    best=np.argmax(power,axis=1)
    direction=np.take_along_axis(signed,best[:,None,None,:,:],axis=2)[:,:,0]
    # A local rank-one Wiener estimator. Keep the measured temporal *shape*
    # intact so a reversing perturbation can cancel in the desired sum.
    z2=np.sum(direction**2,axis=1)
    unit=direction/np.sqrt(np.maximum(z2[:,None],1.e-14))
    amp=np.sum(unit*inc/sd[:,:,None,None],axis=1)
    weight=np.maximum(0.,1.-6./np.maximum(z2,6.))
    weight=gaussian_filter(weight,(0.,.60,.60),mode='wrap')
    est=weight*amp*np.sum(unit*sd[:,:,None,None],axis=1)
    field_peak=z2.max(axis=(1,2))
    return est,field_peak


def _dot(a,b):
    """Real inner product on the half-plane representation."""
    return np.sum(a.real*b.real+a.imag*b.imag,axis=-1)


def _correlate(z):
    # Float32 FFT is sufficient for finding initial guesses; refinement is float64.
    return _expand((z[:,:,None,:]*MATCH).astype(np.complex64))


def _search(corr,profiles):
    # corr is B × 4 × scales × 32 × 32. Every field is searched identically.
    if profiles is None:
        power=np.sum(corr*corr,axis=1,keepdims=True)
    else:
        shape=(len(corr),profiles.shape[1],len(MATCH),H,H)
        power=(profiles.astype('f4')@corr.reshape(len(corr),4,-1)).reshape(shape)**2
    ids=power.reshape(len(corr),-1).argmax(1)
    label,t,j,i=np.unravel_index(ids,power.shape[1:])
    sx,sy,angle=_PARAMS[t].T
    params=np.column_stack([i/H,j/H,np.log(sx),np.log(sy)])
    time=None if profiles is None else profiles[np.arange(len(corr)),label]
    return params,angle,time


def _response(p,orient):
    u,v=orient
    cx,cy,lx,ly=p.T
    b1=-(RAD*np.exp(lx)[:,None]*u)**2
    b2=-(RAD*np.exp(ly)[:,None]*v)**2
    # Projected center is in block-index coordinates. The common 1.5-native-pixel
    # shift cancels because both observations and model use these same block means.
    shape=np.exp(.5*(b1+b2)-1j*RAD*(cx[:,None]*X+cy[:,None]*Y))
    norm=np.sqrt(np.sum(abs(SOURCE*shape)**2,axis=-1,keepdims=True))
    atom=SOURCE*shape/norm
    raw=shape*BOX/norm
    # Derivative with respect to log width after normalizing the atom.
    weight=abs(atom)**2
    jx=b1-np.sum(weight*b1,axis=1,keepdims=True)
    jy=b2-np.sum(weight*b2,axis=1,keepdims=True)
    jac=np.stack([(-1j*RAD*X)*atom,(-1j*RAD*Y)*atom,jx*atom,jy*atom],axis=1)
    return atom,raw,jac


def _refine(z,params,orient,prof,steps):
    for _ in range(steps):
        atom,raw,jac=_response(params,orient)
        coeff=_dot(z,atom[:,None])
        if prof is not None:
            coeff=np.sum(coeff*prof,axis=1,keepdims=True)*prof
        projected=np.sum(z*coeff[:,:,None],axis=1)
        denom=np.maximum(np.sum(coeff**2,axis=1),1e-10)
        gradient=_dot(jac,projected[:,None])/denom[:,None]
        gram=(jac.real@jac.real.swapaxes(1,2)+jac.imag@jac.imag.swapaxes(1,2))
        gram+=.02*gram*np.eye(4)[None]+1.e-5*np.eye(4)[None]
        move=np.linalg.solve(gram,gradient[...,None]).squeeze(-1)
        params[:,:2]+=np.clip(move[:,:2],-.025,.025)
        params[:,2:]=np.clip(params[:,2:]+np.clip(move[:,2:],-.24,.24),np.log(.025),np.log(.20))
    atom,raw,_=_response(params,orient)
    coeff=_dot(z,atom[:,None])
    if prof is not None:
        coeff=np.sum(coeff*prof,axis=1,keepdims=True)*prof
    var=np.sum(abs(atom)**2*VAR,axis=1)
    signal=np.sum(coeff**2,axis=1)/var
    return atom,raw,coeff,signal,prof,params,orient


def _fit(z,profiles,corr=None):
    if corr is None:corr=_correlate(z)
    params,angle,prof=_search(corr,profiles)
    return _refine(z,params,_rotate(angle),prof,4)


def _pursuit(z,sd,profiles,corr):
    # First candidate is optimized on the original measurements. A distinct second
    # candidate must explain a remaining signal on the same measurements.
    g,h,a,q,t,p1,o1=_fit(z,profiles,corr)
    alone=np.sum(sd*a,axis=1,keepdims=True)*h
    residual=z-a[:,:,None]*g[:,None]
    j,k,b,s,u,p2,o2=_fit(residual,profiles)
    # A single fit can partially absorb a second change even when they are
    # disjoint, because both have been spatially centered. Refine jointly,
    # keeping the originally selected temporal basis and inclusion tests.
    for _ in range(3):
        g,h,a,_,_,p1,_=_refine(z-b[:,:,None]*j[:,None],p1,o1,t,2)
        j,k,b,_,_,p2,_=_refine(z-a[:,:,None]*g[:,None],p2,o2,u,2)
    first=_dot(z,g[:,None])
    second=_dot(z,j[:,None])
    cross=_dot(g,j)
    if profiles is None:
        levels=_CHI
        denominator=np.maximum(.12,1.-cross[:,None]**2)
        coef2=(second-cross[:,None]*first)/denominator
        coef1=first-cross[:,None]*coef2
    else:
        levels=(16.,25.)
        cross*=np.sum(t*u,axis=1)
        first=np.sum(first*t,axis=1)
        second=np.sum(second*u,axis=1)
        gain=(second-cross*first)/np.maximum(.12,1.-cross**2)
        coef2=u*gain[:,None]
        coef1=t*(first-cross*gain)[:,None]
    both=np.sum(sd*coef1,axis=1,keepdims=True)*h+np.sum(sd*coef2,axis=1,keepdims=True)*k
    result=[]
    for limit in levels:
        candidate=np.where(((s>=limit)&(abs(cross)<.92))[:,None],both,alone)
        # The final aperture is applied once by the shared reconstruction module.
        result.append(_expand(2*np.where((q>=limit)[:,None],candidate,0.)))
    return result


def predict(delta,features):
    """Return six B×32×32 signed corrections for the caller's unchanged projector."""
    d=np.asarray(delta)
    f=np.asarray(features)
    if (d.ndim!=4 or d.shape[1:]!=(4,H,H) or f.shape!=(len(d),12,H,H)
            or not 0<len(d)<=256 or d.dtype.kind!='f' or f.dtype.kind!='f'
            or not np.isfinite(d).all() or not np.isfinite(f).all()):
        raise ValueError('Require finite float B×4×32×32 differences and B×12×32×32 features.')
    inc,sd,z=_whiten(d.astype('f8'),f)
    local,peak=_local(inc,sd,z)
    controls=[np.where((peak>=q)[:,None,None],local,0.) for q in _CHI]
    profiles=_PROFILE[None]/sd[:,None,:]
    profiles/=np.linalg.norm(profiles,axis=2,keepdims=True)
    common=_correlate(z)
    controls+=_pursuit(z,sd,None,common)
    controls+=_pursuit(z,sd,profiles,common)
    result={}
    for name,x in zip(NAMES,controls,strict=True):
        x=x-x.mean((1,2),keepdims=True)
        cast=np.ascontiguousarray(x,dtype='f4')
        if not np.isfinite(cast).all():raise ArithmeticError('Invalid analytical output')
        result[name]=cast
    return result
