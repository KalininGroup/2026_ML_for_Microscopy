"""A causal, four-thermometer thermal-memory certificate. NumPy only.

Expects the public nominal setup dictionary in the 5 percent calibration box
of heaters15/rescan15.py. Does not import the trial, fit a model or use any
hidden instrument parameter. See METHOD.md for the required assumptions.
"""
from dataclasses import dataclass
import numpy as np


R_MIN, R_MAX = .95, 1.05
RHO = .05
FIRST = 96.0041015625
LABELS = (0,8,27,35)
LAGS = (1.2,1.9,2.6,3.3)
_K_PAD = 5.e-11
_Z_PAD = 1.e-10
_NM_PAD = 2.e-8
_R_PAD = 2.e-10


@dataclass(frozen=True)
class Guard:
    rates: np.ndarray
    drive: np.ndarray
    known_positive: np.ndarray
    known_negative: np.ndarray
    lag: np.ndarray
    observers: tuple
    weights: np.ndarray
    A: np.ndarray
    Aerr: np.ndarray
    sensitivity: np.ndarray
    decay: np.ndarray
    carry: np.ndarray
    future_tail: np.ndarray
    probe_gain: np.ndarray
    first: float


def prepare(m, *, first_time_s=FIRST, max_wait=1800):
    """Prepare once from the nominal 40-node network, modes and six loads.

    m uses keys n, r, U, ids, D and A, with no fitted parameters or outcomes.
    The original four-probe fallback uses its fixed nominal hardware and 5%
    box. It is disabled at an earlier first exposure than the declared clock.
    """
    n=m["n"]
    rates,U,D,A=(np.asarray(m[k],dtype=float) for k in ("r","U","D","A"))
    S=np.asarray(n.S,dtype=float)
    ids=np.asarray(m["ids"])
    first=float(first_time_s)
    if (rates.shape!=(40,) or U.shape!=(40,40) or D.shape!=(40,6) or
        A.shape!=(6,3) or S.shape!=(40,) or tuple(ids)!=LABELS or
        not all(np.isfinite(a).all() for a in (rates,U,D,A,S)) or
        not np.all(np.diff(rates)>0) or rates[0]<=0 or np.any(S<0) or
        not np.allclose(D@A,n.P,rtol=0,atol=1.e-12) or
        not np.isfinite(first) or first<0 or int(max_wait)!=max_wait or max_wait<0):
        raise ValueError("Check nominal network, SW/SE/NW/NE order and sampling clock")
    nominal=U.T@S
    delta=RHO*(np.abs(U).T@S)
    drive=(np.abs(nominal)+delta)/rates
    corner=U[ids]
    observers=[]
    for k in (2,3,4):
        left=np.linalg.pinv(corner[:,:k])
        # Keep the actual inverse residual even for the four selected columns.
        R=np.abs(left@corner-np.eye(k,40))
        R+=1.e-13*(1.+np.abs(left)@np.abs(corner))
        observers.append((left,R))
    weights=U.T@D
    E=RHO*np.abs(A)
    sensitivity=np.abs(weights@A)+np.abs(weights)@E
    decay=np.exp(-R_MIN*np.arange(int(max_wait)+1)[:,None]*rates)
    future=np.linalg.norm(sensitivity[4:],axis=1)*np.exp(-R_MIN*first*rates[4:])
    gains=np.full(4,np.inf)
    if first>=FIRST and "box" in m:
        # Use a supplied analytical gain only when it is no smaller than
        # the upward-rounded, established full-box nominal factors.
        ref=np.array([312.911,62.399,312.112,54.865])
        given=np.asarray(m["box"],float)
        if given.shape==(4,) and np.all(given>0):
            gains=np.maximum(given,ref)
    return Guard(rates,drive,nominal>delta+1.e-12,nominal< -delta-1.e-12,
                 np.exp(-1/np.array(LAGS)),tuple(observers),weights[:4],A,E,
                 sensitivity[:4],decay,decay[:,0],future,gains,first)


def command_caps(g, knots):
    """Upper absolute modal state at the end of the supplied heating history.

    Uses only the maximum rise, largest cooling slope and actual duration of
    the final ambient period. No artificial trajectory or hidden state.
    """
    k=np.asarray(knots,dtype=float)
    if (k.ndim!=2 or k.shape[1]!=2 or len(k)<2 or not np.isfinite(k).all() or
        k[0,0]!=0 or np.min(k[:,1])<0 or k[0,1]!=0 or k[-1,1]!=0 or
        np.min(np.diff(k[:,0]))<=0):
        raise ValueError("Expected nonnegative stage rise, ordered knots from zero to ambient")
    hot=np.flatnonzero(k[:,1]>0)
    if not hot.size:
        return np.zeros_like(g.rates)
    elapsed=k[-1,0]-k[hot[-1]+1,0]
    peak=k[:,1].max()
    slope=np.max(-np.diff(k[:,1])/np.diff(k[:,0]))
    z=R_MIN*g.rates
    # Integral against min(peak, slope * age) at the end of cooling.
    return (g.drive*slope/z*(-np.expm1(-z*peak/slope))*np.exp(-z*elapsed)
            *(1+1.e-11)+1.e-14)


def _intervals(g, cap, T, error):
    N=len(T)
    M=g.decay[:N]*cap
    lo=-M[:,:4].copy()
    hi=M[:,:4].copy()
    lo[:,g.known_positive[:4]]=0.
    hi[:,g.known_negative[:4]]=0.
    raw=(T[1:]-g.lag*T[:-1])/(1-g.lag)
    noise=(1+g.lag)/(1-g.lag)*error
    for left,R in g.observers:
        k=len(left)
        center=raw@left.T
        rad=M[1:]@R.T+np.abs(left)@noise+_Z_PAD
        np.maximum(lo[1:,:k],center-rad,out=lo[1:,:k])
        np.minimum(hi[1:,:k],center+rad,out=hi[1:,:k])
    return M,lo,hi


def _rate_interval(rates,lo,hi):
    """Intersect bounds for a single, static multiplier, using past ticks only."""
    q=np.maximum(0.,np.maximum(lo,-hi))
    u=np.maximum(np.abs(lo),np.abs(hi))
    loglo=np.full_like(q,-np.inf)
    np.log(q,out=loglo,where=q>0)
    loghi=np.log(np.maximum(u,1.e-300))
    lower=np.full(len(lo),R_MIN)
    upper=np.full(len(lo),R_MAX)
    for lag in (1,8,32,64,128):
        if lag>=len(lo):
            break
        den=lag*rates[:4]
        a=np.max((loglo[:-lag]-loghi[lag:])/den,axis=1)-_R_PAD
        b=np.min((loghi[:-lag]-loglo[lag:])/den,axis=1)+_R_PAD
        np.maximum(lower[lag:],a,out=lower[lag:])
        np.minimum(upper[lag:],b,out=upper[lag:])
    return np.maximum.accumulate(lower),np.minimum.accumulate(upper)


def _modal_bound(g,M,lo,hi,rate):
    """Bound all later displacement norms, retaining signed thermal sums."""
    n=len(M)
    d=np.exp(-np.multiply.outer(rate,g.first*g.rates[:4]))
    mid=(lo+hi)*(.5*d)
    radius=(hi-lo)*(.5*d)
    c=np.zeros((n,6))
    e=np.zeros((n,3))
    upper=np.zeros(n)
    for j in range(4):
        c+=mid[:,j:j+1]*g.weights[j]
        e+=radius[:,j:j+1]*g.sensitivity[j]
        xyz=np.abs(c@g.A)+np.abs(c)@g.Aerr+e
        np.maximum(upper,np.einsum("ij,ij->i",xyz,xyz),out=upper)
    return (np.sqrt(upper)+M[:,4:]@g.future_tail)*(1+1.e-11)+_NM_PAD


def predict(g, knots, readings, baseline, *, error_K=0., details=False):
    """One causal certificate (nm) per supplied 1 Hz prefix, including wait=0.

    readings[w,c] is the lagged rise plus its fixed baseline. The four
    baseline values must be recorded at initial equilibrium. error_K bounds
    the resulting baseline-subtracted reading error at EVERY tick in K.
    A model conflict yields +inf on that and all subsequent ticks.
    """
    y=np.asarray(readings,float)
    base=np.asarray(baseline,float)
    if (y.ndim!=2 or y.shape[1]!=4 or not 1<=len(y)<=len(g.decay) or
        base.shape!=(4,) or not np.isfinite(base).all()):
        raise ValueError("Expected (W+1) by 4 readings and four cold baselines")
    error=np.broadcast_to(np.asarray(error_K,float),(4,))+_K_PAD
    if np.any(error<_K_PAD) or not np.all(np.isfinite(error)):
        raise ValueError("Need simultaneous nonnegative absolute error bounds")
    T=y-base
    invalid=(~np.isfinite(T)).any(axis=1)|(T < -error).any(axis=1)
    T[invalid]=0.
    M,lo,hi=_intervals(g,command_caps(g,knots),T,error)
    lower,upper=_rate_interval(g.rates,lo,hi)
    invalid|=(lo>hi).any(axis=1)|(lower>upper)
    conflict=np.maximum.accumulate(invalid)
    r=np.minimum(lower,R_MAX)
    modal=_modal_bound(g,M,lo,hi,r)
    if np.isfinite(g.probe_gain).all():
        probe=np.min((T+error)*g.probe_gain,axis=1)
    else:
        probe=np.full(len(T),np.inf)
    carry=g.carry[:len(T)]
    guard=carry*np.minimum.accumulate(np.minimum(modal,probe)/carry)
    guard[conflict]=np.inf
    if details:
        fixed=_modal_bound(g,M,lo,hi,np.full(len(y),R_MIN))
        modal[conflict]=np.inf
        fixed[conflict]=np.inf
        return dict(guard=guard,modal=modal,fixed_rate=fixed,probe=probe,
                    rate_lo=lower,rate_hi=upper,conflict=conflict,
                    state_lo=lo,state_hi=hi)
    return guard
