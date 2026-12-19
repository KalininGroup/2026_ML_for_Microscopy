"""Thermal-memory diagnostics for the linear RC twin. No file or instrument I/O.

Use rates, U, _ = physics.modes(net). U.T @ diag(net.C) @ U = I.
elapsed is in seconds since the end of the previous programme.
amplitudes has one row per thermal mode and three columns in nm.
"""
import numpy as np


def _array(x):
    y = np.asarray(x, dtype=float)
    if not np.isfinite(y).all():
        raise ValueError("Expected finite numeric input")
    return y


def _time(t):
    t = float(t)
    if not np.isfinite(t) or t < 0:
        raise ValueError("Expected a nonnegative elapsed time")
    return t


def _order(rates, amplitudes):
    r, a = _array(rates), _array(amplitudes)
    if r.ndim != 1 or r.size == 0 or r.min() <= 0 or a.shape != (len(r),3):
        raise ValueError("Need positive rates and an n-by-3 modal amplitude matrix")
    perm = np.argsort(r,kind="stable")
    return r[perm], a[perm]


def modal_amplitudes(net, U, terminal_rise):
    """End-of-cycle temperature state in K to signed XYZ amplitudes in nm."""
    C, U, x, P = map(_array,(net.C, U, terminal_rise, net.P))
    if C.ndim!=1 or x.shape!=C.shape or U.shape!=(len(C),len(C)) or P.shape!=(len(C),3):
        raise ValueError("State and physical model dimensions must agree")
    return (U.T @ (C*x))[:,None]*(U.T @ P)


def displacement(rates, amplitudes, elapsed):
    """Actual signed difference at one or more elapsed times, shape (...,3)."""
    r, a = _order(rates,amplitudes)
    t = _array(elapsed)
    if np.any(t<0):
        raise ValueError("Elapsed times must be nonnegative")
    return np.exp(-t[...,None]*r) @ a


def modal_tail(rates, amplitudes, elapsed):
    """Monotone upper bounds on all later XYZ norms and absolute components."""
    r,a = _order(rates,amplitudes)
    prefix = np.cumsum(a*np.exp(-r*_time(elapsed))[:,None],axis=0)
    return float(np.linalg.norm(prefix,axis=1).max()), np.abs(prefix).max(axis=0)


def _dominates_first(c):
    """Sufficient sign test for a sum of increasing-rate exponential terms."""
    nz = np.flatnonzero(c)
    if len(nz)==0:
        return True
    v = c[nz]
    # Terms with the first sign can only improve this lower bound.
    return abs(v[0]) > np.abs(v[v*np.sign(v[0])<0]).sum()


def norm_sign_terms(rates, amplitudes, first_time_s):
    """Leading term and adverse cross terms in d(s) dot (-d'(t))."""
    r,a=_order(rates,amplitudes)
    z=a*np.exp(-r*_time(first_time_s))[:,None]
    cross=(r[:,None]+r[None,:])*(z@z.T)
    return float(r[0]*(z[0]@z[0])),float(np.triu(np.maximum(-cross,0),k=1).sum())


def certified_peaks(rates, amplitudes, elapsed):
    """Bound all later displacements and identify exact extrema where possible.

    norm_monotone certifies the maximum Euclidean norm is at elapsed.
    axis_tight identifies components with at most one later stationary point.
    critical_s gives such later times (seconds after end of first programme).
    NaN means no later extremum found or no sign certificate for that axis.
    Arithmetic is floating point, not validated interval arithmetic.
    """
    r,a = _order(rates,amplitudes)
    t = _time(elapsed)
    bound, axes = modal_tail(r,a,t)
    if np.any(np.diff(r)<=0):
        return dict(norm_nm=bound, axis_nm=axes, norm_monotone=False,
                    axis_tight=np.zeros(3,bool),critical_s=np.full(3,np.nan))
    z = a*np.exp(-r*t)[:,None]
    p = z.sum(axis=0)
    # -p dot p' = positive diagonals plus (lambda_i+lambda_j) times cross terms.
    lead,cost=norm_sign_terms(r,a,t)
    monotone = lead > cost
    if monotone:
        bound=float(np.linalg.norm(p))
    roots = np.full(3,np.nan)
    tight = np.zeros(3,bool)
    for j in range(3):
        b=z[:,j]
        nonzero=np.flatnonzero(b)
        if not len(nonzero):
            tight[j]=True
            continue
        # Rescale the derivative by the slowest exponential on this axis.
        base=r[nonzero[0]]
        u=r-base
        coeff=-r*b
        if not _dominates_first(-u*coeff):
            continue
        def derivative(h):
            return np.exp(-u[nonzero]*h) @ coeff[nonzero]
        start, end = derivative(0.), coeff[nonzero[0]]
        peak=abs(p[j])
        if start*end < 0:
            lo,hi=0.,1.
            for _ in range(64):
                if derivative(hi)*end>=0:
                    break
                hi*=2
            else:
                continue
            for _ in range(64):
                mid=(lo+hi)*.5
                if derivative(mid)*end>=0:
                    hi=mid
                else:
                    lo=mid
            h=(lo+hi)*.5
            roots[j]=t+h
            # Account for the finite bisection bracket using a derivative bound.
            slack=(hi-lo)*(np.exp(-r*lo) @ np.abs(r*b))
            peak=max(peak,abs(np.exp(-r*h) @ b)+slack)
        axes[j]=peak
        tight[j]=True
    return dict(norm_nm=bound,axis_nm=axes,norm_monotone=monotone,
                axis_tight=tight,critical_s=roots)


def timed_peaks(rates, amplitudes, wait, pixel_times):
    """Exact model maxima on released, irregular sample centers.

    Use at most eight locations if the derivative tests succeed. Otherwise
    compare all supplied times in small chunks. Sorting is by time, not address.
    """
    times=np.sort(_array(pixel_times).ravel())
    if len(times)==0 or times[0]<0:
        raise ValueError("Supply a nonempty nonnegative raster clock")
    wait=_time(wait)
    proof=certified_peaks(rates,amplitudes,wait+times[0])
    direct=not (proof["norm_monotone"] and proof["axis_tight"].all())
    if direct:
        chosen=times
    else:
        ids={0,len(times)-1}
        for root in proof["critical_s"]:
            if np.isfinite(root):
                i=np.searchsorted(times,root-wait)
                ids.update([max(0,i-1),min(i,len(times)-1)])
        chosen=times[sorted(ids)]
    values=np.vstack([displacement(rates,amplitudes,wait+chosen[i:i+512])
                      for i in range(0,len(chosen),512)])
    norm=np.linalg.norm(values,axis=1)
    by_axis=np.abs(values).argmax(axis=0)
    return dict(norm_nm=float(norm.max()),norm_time_s=float(chosen[norm.argmax()]),
                axis_signed_nm=values[by_axis,np.arange(3)],
                axis_times_s=chosen[by_axis],evaluated_pixels=len(chosen),
                fallback=direct)


def minimum_wait(rates, amplitudes, first_time_s, tolerance_nm):
    """First whole second certified for all later XYZ norms from first exposure."""
    r,a=_order(rates,amplitudes)
    first=_time(first_time_s)
    tol=float(tolerance_nm)
    if not np.isfinite(tol) or tol<=0:
        raise ValueError("Tolerance must be finite and positive")
    # If the sign test holds from the first exposure it persists forever.
    sharp=certified_peaks(r,a,first)["norm_monotone"]
    def value(w):
        if sharp:
            return float(np.linalg.norm(displacement(r,a,first+w)))
        return modal_tail(r,a,first+w)[0]
    if value(0)<=tol:
        return 0
    lo,hi=0,1
    while value(hi)>tol:
        lo,hi=hi,hi*2
        if hi>2**52:
            raise OverflowError("Requested wait outside numeric range")
    while hi-lo>1:
        mid=(lo+hi)//2
        if value(mid)<=tol:
            hi=mid
        else:
            lo=mid
    return hi


def repeated_tail(rates, amplitudes, first_time_s, cycle_s, wait_s):
    """Bound all identical repeats against a cold cycle at the same times.

    Returns (upper_nm, sharp). If sharp is true the supremum is the first
    exposure in the limiting periodic history. No cancellation is assumed
    if the cross-time sign test fails.
    """
    r,a=_order(rates,amplitudes)
    first,cycle,wait=map(_time,(first_time_s,cycle_s,wait_s))
    if cycle<=0 or first>cycle:
        raise ValueError("First exposure must lie inside a positive cycle")
    lead,cost=norm_sign_terms(r,a,first)
    den=-np.expm1(-r*(cycle+wait))
    if lead>cost:
        value=(np.exp(-r*(first+wait))/den) @ a
        return float(np.linalg.norm(value)),True
    envelope=modal_tail(r,a,first+wait)[0]
    return float(envelope/den[0]),False


def repeated_wait(rates, amplitudes, first_time_s, cycle_s, tolerance_nm):
    """First guaranteed whole-second extra ambient dwell for all repeats."""
    tol=float(tolerance_nm)
    if not np.isfinite(tol) or tol<=0:
        raise ValueError("Tolerance must be finite and positive")
    def value(w):
        return repeated_tail(rates,amplitudes,first_time_s,cycle_s,w)[0]
    if value(0)<=tol:
        return 0
    lo,hi=0,1
    while value(hi)>tol:
        lo,hi=hi,hi*2
        if hi>2**52:
            raise OverflowError("Requested wait outside numeric range")
    while hi-lo>1:
        mid=(lo+hi)//2
        if value(mid)<=tol:
            hi=mid
        else:
            lo=mid
    return hi


def lag_kernel(C, rates, U, corners, lags, seconds):
    """Map a past nonnegative state to current debiased 1 Hz readings.

    The contribution of the carried filter state at the start of this
    unheated period is deliberately omitted, giving a lower observation.
    """
    C,r,U,tau=map(_array,(C,rates,U,lags))
    ids=np.asarray(corners)
    L=int(seconds)
    if (L!=seconds or L<1 or r.ndim!=1 or C.shape!=r.shape or U.shape!=(len(C),len(C))
        or ids.ndim!=1 or ids.dtype.kind not in "iu" or not 1<=ids.size<=4
        or tau.shape!=ids.shape or ids.min()<0 or ids.max()>=len(C)
        or min(C.min(),r.min(),tau.min())<=0):
        raise ValueError("Need positive network, 1–4 corner lags and integer L >= 1")
    rho=1/tau[:,None]
    diff=np.abs(rho-r[None,:])
    series=np.full_like(diff,float(L))
    np.divide(-np.expm1(-L*diff),-np.expm1(-diff),out=series,where=diff>0)
    # (1-a) sum_{s=1}^L a^(L-s) exp(-rate*s), including a=exp(-rate).
    gain=-np.expm1(-rho)*np.exp(-r[None,:]-(L-1)*np.minimum(rho,r[None,:]))*series
    return ((U[ids]*gain) @ U.T)*C[None,:]


def thermal_memory(net, rates, U, terminal_rise, corners, lags,
                   terminal_debiased_reading, wait_s):
    """Residual 40-node and lag-filter differences at an integer restart tick.

    A nonnegative passive heat network has a sup-norm contraction. The
    largest absolute discrepancy at restart bounds the entire next cycle.
    The sensor states must be carried to the restart without re-zeroing.
    """
    x,r,V,tau,y=map(_array,(terminal_rise,rates,U,lags,terminal_debiased_reading))
    j=_time(wait_s)
    if j!=int(j) or y.shape!=tau.shape or x.shape!=r.shape or V.shape!=(len(r),len(r)):
        raise ValueError("Use consistent state dimensions and integer elapsed seconds")
    if j:
        sensor=np.exp(-j/tau)*y+lag_kernel(net.C,r,V,corners,tau,j)@x
        internal=V@(np.exp(-r*j)*(V.T@(net.C*x)))
    else:
        sensor=y.copy()
        internal=x.copy()
    upper=max(float(np.max(np.abs(internal))),float(np.max(np.abs(sensor))))
    return dict(upper_K=upper,nodes_K=internal,filters_K=sensor)


def thermal_wait(net, rates, U, terminal_rise, corners, lags,
                 terminal_debiased_reading, tolerance_K):
    """First whole-second wait for every internal rise and lag state in K."""
    tol=float(tolerance_K)
    if not np.isfinite(tol) or tol<=0:
        raise ValueError("Tolerance must be finite and positive")
    def bound(w):
        return thermal_memory(net,rates,U,terminal_rise,corners,lags,
                              terminal_debiased_reading,w)["upper_K"]
    if bound(0)<=tol:
        return 0
    lo,hi=0,1
    while bound(hi)>tol:
        lo,hi=hi,hi*2
        if hi>2**52:
            raise OverflowError("Requested wait outside numeric range")
    while hi-lo>1:
        mid=(lo+hi)//2
        if bound(mid)<=tol:
            hi=mid
        else:
            lo=mid
    return hi


def sensor_factors(net, rates, U, corners, lags, ambient_s, first_time_s):
    """Sufficient nm/K factors for single corners and their arithmetic mean.

    Requires a nonnegative RC system, prior heat rises and carried,
    bias-corrected nonnegative sensor states. No unknown external heating.
    Last returned factor is for the arithmetic mean, after the single probes.
    """
    L=int(ambient_s)
    R=lag_kernel(net.C,rates,U,corners,lags,ambient_s)
    target=L+_time(first_time_s)
    shape=U.T @ net.P
    # One column per hypothetical unit node rise. These are operator bounds,
    # not experimental histories or synthetic observations.
    M=np.array([modal_tail(rates,(U[j]*net.C[j])[:,None]*shape,target)[0]
                for j in range(len(net.C))])
    rows=np.vstack((R,R.mean(axis=0)))
    factors=np.full(len(rows),np.inf)
    for i,line in enumerate(rows):
        if np.all(line>0):
            factors[i]=np.max(M/line)
    return factors


def sensor_bound(factors, debiased_rise_K, error_K=0.):
    """Upper bound from lagged readings and simultaneous absolute errors."""
    r=_array(debiased_rise_K)
    f=np.asarray(factors,dtype=float)
    error=np.broadcast_to(_array(error_K),r.shape)
    if (r.ndim!=1 or f.shape!=(r.size+1,) or np.any(error<0) or
        np.isnan(f).any() or (f<0).any() or np.min(r+error)<0):
        raise ValueError("Readings inconsistent with nonnegative correctable rises")
    upper=np.append(r+error,np.mean(r+error))
    ok=np.isfinite(f)
    if not ok.any():
        return np.inf
    return float(np.min(upper[ok]*f[ok]))


def stage_sensor_factors(net, rates, U, corners, lags, first_time_s, bins=60):
    """Sufficient per-probe gains for arbitrary nonnegative stage-only forcing.

    Assumes initial equilibrium, 1 Hz lag recurrence continuously updated
    through the restart tick, and unchanged network and mechanical response.
    Returns upper and asymptotic lower gain, each in nm/K. The proof uses
    exact impulse-age bands, not a sampled grid of heating trajectories.
    """
    r,U,tau=map(_array,(rates,U,lags))
    ids=np.asarray(corners)
    first=_time(first_time_s)
    if (r.ndim!=1 or r.size<2 or np.any(np.diff(r)<=0) or r[0]<=0 or
        U.shape!=(len(r),len(r)) or ids.ndim!=1 or not 1<=len(ids)<=4 or
        ids.dtype.kind not in "iu" or ids.min()<0 or ids.max()>=len(r) or
        tau.shape!=ids.shape or tau.min()<=0 or int(bins)!=bins or bins<1):
        raise ValueError("Use increasing rates, selected corners, positive lags and integer bins")
    bins=int(bins)
    b=U.T@net.S
    load=U[ids]*b
    mech=(U.T@net.P)*b[:,None]
    decay=np.exp(-r)
    alpha=np.exp(-1/tau)
    coeff=np.zeros_like(load)
    young=np.zeros(len(ids))
    for n in range(bins):
        # A unit stage impulse aged n+f seconds contributes a nonnegative
        # corner response. The youngest n+1 samples give this lagged kernel
        # with the common factor exp(-rates*f) left out.
        coeff=alpha[:,None]*coeff+(1-alpha[:,None])*load*np.exp(-r*n)
        prefix=np.cumsum(coeff,axis=1)
        vec=np.cumsum(mech*np.exp(-r*(first+n))[:,None],axis=0)
        envelope=np.maximum.accumulate(np.linalg.norm(vec,axis=1))
        if n+1 < bins:
            # 0 <= f < 1. The remaining Abel weights from k onward sum
            # to exp(-rates[k]*f), at least exp(-rates[k]).
            mins=np.minimum.accumulate(prefix[:,::-1],axis=1)[:,::-1]
            low=np.max(mins*decay[None,:],axis=1)
            good=(prefix.min(axis=1)>=0)&(low>0)
            bound=np.full(len(ids),np.inf)
            bound[good]=envelope[-1]/low[good]
            young=np.maximum(young,bound)
        else:
            # All f >= 0, even arbitrarily old impulses. Earlier samples
            # of a positive temperature history can only add to the reading.
            old=np.full(len(ids),np.inf)
            good=prefix.min(axis=1)>0
            old[good]=np.max(envelope[None,:]/prefix[good],axis=1)
    slow=np.zeros(len(ids))
    visible=(load[:,0]>0)&(alpha<decay[0])
    slow[visible]=(np.linalg.norm(mech[0])*np.exp(-r[0]*first)
                   *(1-alpha[visible]/decay[0])
                   /(load[visible,0]*(1-alpha[visible])))
    return dict(upper_nm_per_K=np.maximum(young,old),
                slow_lower_nm_per_K=slow,young_nm_per_K=young,old_nm_per_K=old)


def update_stage_bound(gains, debiased_rise_K, error_K=0., *,
                       previous_nm=None, slow_rate=None, elapsed_s=1.):
    """Bound the next raster using only probes and, optionally, a prior bound.

    Reuse a previous bound only if the intervening stage rise is exactly
    zero and the first-exposure delay and all model assumptions are unchanged.
    Give absolute errors that hold simultaneously across sensors and checks.
    """
    g=np.asarray(gains,dtype=float)
    y=_array(debiased_rise_K)
    err=np.broadcast_to(_array(error_K),y.shape)
    if (g.shape!=y.shape or not y.size or np.isnan(g).any() or
        np.any(g<0) or np.any(err<0) or np.any(y+err<0)):
        raise ValueError("Check sensor gains, bias removal and nonnegative rises")
    ok=np.isfinite(g)
    value=float(np.min(g[ok]*(y+err)[ok])) if np.any(ok) else np.inf
    if previous_nm is not None:
        if slow_rate is None or not np.isfinite(slow_rate) or slow_rate<=0:
            raise ValueError("Supply the slowest positive thermal rate")
        prior=_time(previous_nm)*np.exp(-slow_rate*_time(elapsed_s))
        value=min(value,prior)
    return float(value)
