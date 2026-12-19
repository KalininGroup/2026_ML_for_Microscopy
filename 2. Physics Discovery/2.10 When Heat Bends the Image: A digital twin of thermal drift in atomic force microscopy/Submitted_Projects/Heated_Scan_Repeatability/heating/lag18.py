"""A deterministic thermal reset certificate from directly lagged thermometry.

Only nominal apparatus constants, paid thermometer readings and commanded
stage knots enter the calculation. No likelihood or fitted error cutoffs.
See METHOD.md for the calibration class and simultaneous-error convention.
"""
from dataclasses import dataclass
import numpy as np

_RHO = .05
_LMIN = .95
_LMAX = 1.05
_FIRST = 96.0041015625
_AGE = (5,15,35,65,110,180,280)
_LAG = (1.2,1.9,2.6,3.3)
_NM = 3.e-8


@dataclass(frozen=True)
class Guard:
    rates: np.ndarray
    clock: np.ndarray
    sites: np.ndarray
    lagmap: np.ndarray
    carry0: np.ndarray
    rem_obs: np.ndarray
    rem_state: np.ndarray
    W: np.ndarray
    A: np.ndarray
    E: np.ndarray
    abs_load: np.ndarray
    fast: np.ndarray
    carry: np.ndarray
    gains: np.ndarray
    first: float
    max_wait: int


def prepare(m, *, first_time_s=_FIRST, max_wait=1800, bins=16):
    """Precompute the 1 Hz lag convolution, response curvature and fast tail."""
    lam,U,D,A=(np.asarray(m[k],float) for k in ("r","U","D","A"))
    S=np.asarray(m["n"].S,float)
    ids=np.asarray(m["ids"])
    first=float(first_time_s)
    if (lam.shape!=(40,) or U.shape!=(40,40) or D.shape!=(40,6) or
        A.shape!=(6,3) or S.shape!=(40,) or tuple(ids)!=(0,8,27,35) or
        not all(np.isfinite(a).all() for a in (lam,U,D,A,S,first)) or
        np.any(S<0) or S.max()<=0 or np.any(np.diff(lam)<=0) or
        lam[0]<=0 or first<0 or int(max_wait)!=max_wait or not 0<=max_wait<=1800
        or int(bins)!=bins or not 1<=bins<=128 or
        not np.allclose(D@A,m["n"].P,rtol=0,atol=1.e-12)):
        raise ValueError("Expected the nominal 40-node model and SW,SE,NW,NE channel order")
    clock=np.linspace(_LMIN,_LMAX,int(bins)+1)
    active=S>0
    sites=U[active].T*S[active]
    # For a unit contribution at wait zero, the subsequent lag state after
    # subtracting alpha**t times the actual initial reading is the sum of
    # a geometric sequence. Use the continuous formula at a repeated pole.
    rho=1/np.asarray(_LAG)
    sensor=U[ids]
    t=np.repeat(np.asarray(_AGE,float),4)
    channel=np.tile(np.arange(4),len(_AGE))
    p=rho[channel]
    rate=clock[:,None,None]*lam
    diff=np.abs(rate-p[:,None])
    ratio=np.broadcast_to(t[:,None],diff.shape).copy()
    np.divide(-np.expm1(-t[:,None]*diff),-np.expm1(-diff),out=ratio,where=diff>0)
    decay=np.exp(-rate-np.minimum(rate,p[:,None])*(t[:,None]-1))
    lagmap=decay*ratio*(-np.expm1(-p[:,None]))*sensor[channel]
    carry0=np.exp(-t*p)
    # Per kelvin of maximum commanded heating. Bound f''(r) through the
    # integral of |x^2 - 2x| exp(-x) above the minimum elapsed age.
    ramp=np.arange(0,_AGE[-1]+1)
    x=_LMIN*ramp[:,None]*lam
    tail=x*x*np.exp(-x)
    tail=np.where(x<2,8*np.exp(-2.)-tail,tail)
    coeff=((_LMAX*np.abs(sites).sum(axis=1))/(_LMIN**2*lam))*(np.max(np.diff(clock))**2/8)
    remainder=tail*coeff
    past=t[:,None]-ramp[None,:]
    kernel=np.where((ramp>0)&(past>=0),
                    -np.expm1(-p[:,None])*np.exp(-p[:,None]*np.maximum(0,past)),0.)
    rem_obs=((kernel@remainder)*np.abs(sensor[channel])).sum(axis=1)
    W=U.T@D
    E=_RHO*np.abs(A)
    amp=np.abs(W@A)+np.abs(W)@E
    w=np.arange(int(max_wait)+1)
    fast=np.exp(-_LMIN*(first+w[:,None])*lam[4:])*np.linalg.norm(amp[4:],axis=1)
    carry=np.exp(-_LMIN*lam[0]*w)
    gains=np.full(4,np.inf)
    if first>=_FIRST and "box" in m:
        base=np.asarray(m["box"],float)
        if base.shape==(4,) and np.all(base>0):
            gains=np.maximum(base,[312.911,62.399,312.112,54.865])
    return Guard(lam,clock,sites,lagmap,carry0,rem_obs,remainder[0],W[:4],A,E,
                 amp[:4],fast,carry,gains,first,int(max_wait))


def _thermal(g,knots):
    """Terminal coefficients and lagged response to each unit source gain."""
    p=np.asarray(knots,float)
    if (p.ndim!=2 or p.shape[1]!=2 or len(p)<2 or not np.isfinite(p).all()
        or p[0,0]!=0 or p[0,1]!=0 or p[-1,1]!=0 or np.min(p[:,1])<0
        or np.any(np.diff(p[:,0])<=0)):
        raise ValueError("Expected ordered, nonnegative heater knots from and to ambient")
    rates=g.clock[:,None]*g.rates
    length=np.diff(p[:,0])
    x=rates[:,:,None]*length
    h=-np.expm1(-x)/x
    right=(1-h)/x
    small=x<1.e-4
    z=x[small]
    right[small]=.5-z/6+z*z/24-z**3/120
    lag=p[-1,0]-p[1:,0]
    integral=np.sum(np.exp(-rates[:,:,None]*lag)*length*
                    ((h-right)*p[:-1,1]+right*p[1:,1]),axis=2)
    coeff=(g.clock[:,None]*integral)[:,:,None]*g.sites
    R=g.lagmap@coeff
    peak=np.max(p[:,1])
    # Fast modes only require an unconditional cap. Keeping the integral
    # retains all known cooling, including zero-valued trailing intervals.
    Mfast=_LMAX**2*integral[0,4:]*np.sum(np.abs(g.sites[4:]),axis=1)
    return coeff[:,:4,:],R,Mfast,g.rem_state[:4]*peak+1.e-9,g.rem_obs*peak+1.e-10


def _support(B):
    mid=B.sum(axis=-1)
    rad=_RHO*np.abs(B).sum(axis=-1)
    return mid-rad,mid+rad


def _clip(l,u,F0,F1):
    """Intersect fractional clock coordinate with affine inequalities <= 0."""
    # All arrays have one row per adjacent clock interval.
    bad=np.any((F0>0)&(F1>0),axis=1)
    climb=(F0<=0)&(F1>0)
    fall=(F0>0)&(F1<=0)
    root=np.zeros_like(F0)
    np.divide(-F0,F1-F0,out=root,where=climb|fall)
    l=np.maximum(l,np.max(np.where(fall,root-1.e-9,0.),axis=1))
    u=np.minimum(u,np.min(np.where(climb,root+1.e-9,1.),axis=1))
    l[bad]=2.
    return l,u


def _restrict(l,u,R,obs,error,score):
    # Use both uncombined sensor equations and one signed clock contrast.
    # Endpoints share the SAME gain vector over the whole history.
    low,high=_support(R)
    l,u=_clip(l,u,(low-obs-error)[:-1],(low-obs-error)[1:])
    l,u=_clip(l,u,(obs-high-error)[:-1],(obs-high-error)[1:])
    y=score@obs
    half=np.abs(score)@error+1.e-10
    lower0,upper0=_support(np.einsum("bk,bki->bi",score,R[:-1]))
    lower1,upper1=_support(np.einsum("bk,bki->bi",score,R[1:]))
    low=np.column_stack([lower0-y-half,y-upper0-half])
    high=np.column_stack([lower1-y-half,y-upper1-half])
    return _clip(l,u,low,high)


def _duals(C,R,error):
    # Least squares selects contrasts. All subsequent error bounds are
    # signed box supports, not standard errors of the regression.
    mid=.5*(R[:-1]+R[1:])
    target=.5*(C[:-1]+C[1:])
    denom=mid@mid.swapaxes(1,2)
    idx=np.arange(denom.shape[-1])
    denom[:,idx,idx]+=np.maximum(1.e-9,(error/_RHO)**2)
    slope=(R[1:]-R[:-1]).sum(axis=2)
    rhs=np.concatenate([mid@target.swapaxes(1,2),slope[:,:,None]],axis=2)
    out=np.linalg.solve(denom,rhs)
    score=out[:,:,-1]
    score/=np.maximum(1.e-15,np.max(np.abs(score),axis=1,keepdims=True))
    return out[:,:,:4].swapaxes(1,2),score


def _hull(l,u,a,b,c,d):
    L=l[:,None]
    H=u[:,None]
    return (a+np.minimum((c-a)*L,(c-a)*H),
            b+np.maximum((d-b)*L,(d-b)*H))


def _curve(g,l,u,lo,hi,where,ticks):
    """One enclosure for the selected wait and clock-bin pairs."""
    r=g.clock[:-1]+l*np.diff(g.clock)
    factor=np.exp(-(g.first+ticks[:,None])*r[where,None]*g.rates[:4])
    m=.5*(hi[where]+lo[where])*factor
    d=.5*(hi[where]-lo[where])*factor
    c=np.zeros((len(where),6))
    err=np.zeros((len(where),3))
    bound=np.zeros(len(where))
    for j in range(4):
        c+=m[:,j:j+1]*g.W[j]
        err+=d[:,j:j+1]*g.abs_load[j]
        xyz=np.abs(c@g.A)+np.abs(c)@g.E+err
        np.maximum(bound,np.einsum("ij,ij->i",xyz,xyz),out=bound)
    return np.sqrt(bound)


def predict(g,knots,readings,baseline,error_K=.001,*,details=False):
    """One upper bound in nm for every supplied 1 Hz prefix after heating.

    error_K bounds every baseline-subtracted reading error, simultaneously.
    The error is not a standard deviation. Tick 0 is the heater history end.
    """
    y=np.asarray(readings,float)
    base=np.asarray(baseline,float)
    if (y.ndim!=2 or y.shape[1]!=4 or not 1<=len(y)<=g.max_wait+1 or
        base.shape!=(4,) or not np.isfinite(base).all()):
        raise ValueError("Supply (N,4) readings and four cold baseline values")
    err=np.broadcast_to(np.asarray(error_K,float),(4,))+1.e-10
    if np.any(err<1.e-10) or not np.isfinite(err).all():
        raise ValueError("Nonnegative simultaneous error required")
    T=y-base
    invalid=(~np.isfinite(T)).any(axis=1)|(T < -err).any(axis=1)
    T[invalid]=0.
    N=len(T)
    C,R,Mfast,Cerr,Rerr=_thermal(g,knots)
    visits=np.asarray([t for t in _AGE if t<N],dtype=int)
    h=4*len(visits)
    observed=T[visits].ravel()-g.carry0[:h]*np.tile(T[0],len(visits))
    uncertainty=Rerr[:h]+(1+g.carry0[:h])*np.tile(err,len(visits))
    lower,upper=_support(C)
    l=np.zeros(len(g.clock)-1)
    u=np.ones_like(l)
    lo=np.minimum(lower[:-1],lower[1:])-Cerr
    hi=np.maximum(upper[:-1],upper[1:])+Cerr
    starts=[0,*visits,N]
    bound=np.full(N,np.inf)
    rate_lo=np.full(N,np.nan)
    rate_hi=np.full(N,np.nan)
    survivors=np.zeros(N,dtype=int)
    for f,(begin,end) in enumerate(zip(starts,starts[1:])):
        if f:
            # Only thermometer values released through begin are used.
            m=4*f
            X=R[:,:m,:]
            obs=observed[:m]
            error=uncertainty[:m]
            weights,clock_score=_duals(C,X,error)
            l,u=_restrict(l,u,X,obs,error,clock_score)
            prior_lo,prior_hi=_hull(l,u,lower[:-1],upper[:-1],lower[1:],upper[1:])
            lo=np.maximum(lo,prior_lo-Cerr)
            hi=np.minimum(hi,prior_hi+Cerr)
            lhs0,rhs0=_support(C[:-1]-weights@X[:-1])
            lhs1,rhs1=_support(C[1:]-weights@X[1:])
            corr_lo,corr_hi=_hull(l,u,lhs0,rhs0,lhs1,rhs1)
            estimate=weights@obs
            allowance=Cerr+np.abs(weights)@error+1.e-9
            lo=np.maximum(lo,estimate+corr_lo-allowance)
            hi=np.minimum(hi,estimate+corr_hi+allowance)
            l[np.any(lo>hi,axis=1)]=2.
        keep=np.flatnonzero(l<=u)
        if not len(keep):
            invalid[begin:]=True
            break
        rate_lo[begin:end]=(g.clock[:-1]+l*np.diff(g.clock))[keep].min()
        rate_hi[begin:end]=(g.clock[:-1]+u*np.diff(g.clock))[keep].max()
        survivors[begin:end]=len(keep)
        ticks=np.repeat(np.arange(begin,end),len(keep))
        where=np.tile(keep,end-begin)
        candidates=_curve(g,l,u,lo,hi,where,ticks)
        bound[begin:end]=candidates.reshape(end-begin,len(keep)).max(axis=1)
    modal=(bound+g.fast[:N]@Mfast)*(1+1.e-10)+_NM
    probe=np.full(N,np.inf)
    if np.isfinite(g.gains).all():
        probe=np.min((T+err)*g.gains,axis=1)
    carry=g.carry[:N]
    guard=carry*np.minimum.accumulate(np.minimum(modal,probe)/carry)
    conflict=np.maximum.accumulate(invalid)
    guard[conflict]=np.inf
    if details:
        return dict(guard=guard,modal=modal,probe=probe,rate_lo=rate_lo,
                    rate_hi=rate_hi,bins=survivors,conflict=conflict)
    return guard
