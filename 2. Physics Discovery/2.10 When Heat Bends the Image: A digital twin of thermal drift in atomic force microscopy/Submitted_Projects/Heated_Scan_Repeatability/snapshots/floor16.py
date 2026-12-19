"""Mechanical-information floor for a cold-versus-repeat XYZ tolerance.

Evaluator only. No simulation, random draws, fitted thresholds, history I/O or
mechanical truth. Rates and terminal modal temperatures are privileged inputs.
Time is in seconds after the end of heating, displacement in nm.
"""
from decimal import Decimal, Context, ROUND_FLOOR, ROUND_CEILING, ROUND_HALF_EVEN
from functools import lru_cache
import math
import numpy as np

_L = Context(prec=48, rounding=ROUND_FLOOR)
_H = Context(prec=48, rounding=ROUND_CEILING)
_N = Context(prec=48, rounding=ROUND_HALF_EVEN)
_ZERO = Decimal(0)
_TIMES = (96.+1.25*np.arange(128)[:,None]+1.05*(np.arange(128)[None,:]+.5)/128.).ravel()
_TIMES.setflags(write=False)


def _dec(x):
    return Decimal.from_float(float(x))


def _scale(a, lo, hi):
    """Multiply an interval by one exact scalar."""
    if a < 0:
        lo,hi = hi,lo
    return _L.multiply(a,lo),_H.multiply(a,hi)


@lru_cache(maxsize=8)
def _weights(U,D):
    """Enclose U.T @ D without relying on BLAS rounding."""
    columns = [tuple((i,_dec(v)) for i,v in enumerate(col) if v) for col in zip(*D)]
    result = []
    for mode in zip(*U):
        row = []
        for col in columns:
            low = high = _ZERO
            for i,weight in col:
                value = _dec(mode[i])
                low = _L.add(low,_L.multiply(value,weight))
                high = _H.add(high,_H.multiply(value,weight))
            row.append((low,high))
        result.append(tuple(row))
    return tuple(result)


def _support(lo,hi,axes,fraction):
    """Enclose squared box support. Lower bound attained or exceeded by signs."""
    gs = [1 if b>=a.copy_negate() else -1 for a,b in zip(lo,hi)]
    lower2 = upper2 = _ZERO
    signs = []
    for axis in axes:
        p = q = d = e = _ZERO
        for a,b,s,A in zip(lo,hi,gs,axis):
            l,h = _scale(A,a,b)
            p,q = _L.add(p,l),_H.add(q,h)
            left = a if s>0 else b.copy_negate()
            right = max(a.copy_abs(),b.copy_abs())
            d = _L.add(d,_L.multiply(left,A.copy_abs()))
            e = _H.add(e,_H.multiply(right,A.copy_abs()))
        sign = 1 if q >= p.copy_negate() else -1
        signs.append(tuple(sign*s for s in gs))
        pdir = p if sign>0 else q.copy_negate()
        low = max(_ZERO,_L.add(pdir,_L.multiply(fraction,d)))
        high = _H.add(max(p.copy_abs(),q.copy_abs()),_H.multiply(fraction,e))
        lower2 = _L.add(lower2,_L.multiply(low,low))
        upper2 = _H.add(upper2,_H.multiply(high,high))
    return lower2,upper2,tuple(zip(*signs))


class _Box:
    def __init__(self,m,rates,coeff,limit,mechanical):
        r,c,U,D,A = [np.asarray(a,float) for a in
                     (rates,coeff,m["U"],m["D"],m["A"])]
        if (r.ndim!=1 or not len(r) or c.shape!=r.shape or U.shape!=(len(r),len(r))
                or D.shape!=(len(r),6) or A.shape!=(6,3) or np.any(r<=0)
                or not all(np.isfinite(v).all() for v in (r,c,U,D,A))):
            raise ValueError("Expected aligned modal state, positive actual rates, U, six loads and XYZ")
        if "n" in m and not np.allclose(D@A,m["n"].P,rtol=0,atol=1.e-12):
            raise ValueError("Expected the nominal six-load calibration, not realized mechanical truth")
        if "r" in m:
            nominal = np.asarray(m["r"],float)
            if nominal.shape!=r.shape or not np.all(nominal>0):
                raise ValueError("Expected nominal rates in m['r']")
            ratio = r/nominal
            if (not np.allclose(ratio,ratio[0],atol=1.e-12,rtol=0)
                    or not .95-1.e-12 <= ratio[0] <= 1.05+1.e-12):
                raise ValueError("Supply actual rates from one common allowed thermal clock")
        self.fraction = Decimal(str(mechanical))
        if (not self.fraction.is_finite() or not 0<=self.fraction<=1
                or not math.isfinite(limit) or limit<=0):
            raise ValueError("Check the coefficient fraction and positive XYZ tolerance")
        self.limit = limit
        self.limit_lo = _L.multiply(_dec(limit),_dec(limit))
        self.limit_hi = _H.multiply(_dec(limit),_dec(limit))
        perm = np.argsort(r,kind="stable")
        self.r = r[perm]
        self.A = A
        self.b = c[perm,None]*(U[:,perm].T@D)
        self.e = float(self.fraction)*abs(A)
        self.axes = tuple(tuple(_dec(x) for x in axis) for axis in A.T)
        weights = _weights(tuple(map(tuple,U.tolist())),tuple(map(tuple,D.tolist())))
        self.rows = [(_dec(r[j]),[_scale(_dec(c[j]),a,b) for a,b in weights[j]]) for j in perm]
        self.intervals = 0

    def enclose(self,w,a,b,*,prefix=False):
        """Interval over local exposure times [a,b], for an integer wait w."""
        self.intervals += 1
        lo = [_ZERO]*6
        hi = [_ZERO]*6
        first = _L.add(Decimal(int(w)),_dec(a))
        last = _H.add(Decimal(int(w)),_dec(b))
        tail = _ZERO
        for r,terms in self.rows:
            # Decimal.exp is correctly rounded (nearest). Widen by one ulp.
            x = _H.multiply(r,last).copy_negate()
            y = _L.multiply(r,first).copy_negate()
            left = Decimal(1) if not x else max(_ZERO,_N.next_minus(_N.exp(x)))
            right = Decimal(1) if not y else _N.next_plus(_N.exp(y))
            for k,(p,q) in enumerate(terms):
                lo[k] = _L.add(lo[k],_L.multiply(p,left if p>=0 else right))
                hi[k] = _H.add(hi[k],_H.multiply(q,right if q>=0 else left))
            if prefix:
                tail = max(tail,_support(lo,hi,self.axes,self.fraction)[1])
        if prefix:
            return tail
        return _support(lo,hi,self.axes,self.fraction)

    def _prefix_guess(self,w,first):
        z = np.exp(-self.r*(w+first))[:,None]*self.b
        group = np.cumsum(z,axis=0)
        return np.max(np.linalg.norm(abs(group@self.A)+abs(group)@self.e,axis=1))

    def tail_start(self,first):
        """Find an all-future upper certificate. Floating point only proposes."""
        a,b = -1,0
        while self._prefix_guess(b,first)>self.limit:
            a,b = b,2*b+1
            if b>2**51:
                raise OverflowError("wait outside supported range")
        while b-a>1:
            mid = (a+b)//2
            if self._prefix_guess(mid,first)<=self.limit:
                b=mid
            else:
                a=mid
        for _ in range(16):
            bound = self.enclose(b,first,first,prefix=True)
            if bound<=self.limit_lo:
                return b,bound
            b+=1
        raise ArithmeticError("Unable to certify a tail from the proposed bracket")

    def check_raster(self,w,t):
        """Certify a passing finite raster or return an explicit violating corner."""
        largest = _ZERO
        # Always check the first center first, then bisect only uncertain spans.
        stack = ([(1,len(t)-1)] if len(t)>1 else []) + [(0,0)]
        while stack:
            i,j = stack.pop()
            low,high,signs = self.enclose(w,t[i],t[j])
            if low>self.limit_hi:
                return (float(t[i]),signs,low),None
            if high<=self.limit_lo:
                largest = max(largest,high)
                continue
            if i==j:
                raise ArithmeticError("Boundary touches tolerance at working precision")
            mid = (i+j)//2
            stack.extend(((mid+1,j),(i,mid)))
        return None,largest

    def peak(self,w,t):
        """Numerical peak for display. This calculation never decides release."""
        best,time = -1.,None
        for start in range(0,len(t),1024):
            stamp=t[start:start+1024]
            group = np.exp(-np.outer(stamp+w,self.r))@self.b
            peak = np.linalg.norm(abs(group@self.A)+abs(group)@self.e,axis=1)
            k=int(np.argmax(peak))
            if peak[k]>best:
                best,time = float(peak[k]),float(stamp[k])
        return best,time


def _outer_sqrt(square,upper):
    if square==0:
        return 0.
    value = float(_N.sqrt(square))
    return math.nextafter(value,math.inf if upper else -math.inf)


def mechanical_floor(m,rates,coeff,times=None,*,limit_nm=1.,cap_s=1800,
                     mechanical=.05,details=True):
    """Earliest whole second protecting every present and later matched raster.

    m is the public setup dictionary with U, D and nominal A. rates are the
    actual decay rates, coeff the terminal thermal modal state. Neither is
    available to a thermometer controller. The mechanical perturbation half
    width is a decimal fraction applied independently to all 18 entries of A.

    first_safe_s is uncapped. wait_s uses cap+1 as a no-release sentinel.
    The proof treats supplied binary64 model inputs as exact. A numerical
    near-tie fails closed with ArithmeticError. No forcing history is run.
    """
    t = _TIMES if times is None else np.sort(np.asarray(times,float).ravel())
    if (not len(t) or not np.isfinite(t).all() or t[0]<0
            or int(cap_s)!=cap_s or cap_s<0):
        raise ValueError("Expected finite nonnegative exposure times and integer cap")
    box = _Box(m,rates,coeff,float(limit_nm),mechanical)
    upper,safe_bound = box.tail_start(t[0])
    w = upper
    witness = None
    while w:
        witness,peak_bound = box.check_raster(w-1,t)
        if witness is not None:
            break
        safe_bound = max(safe_bound,peak_bound)
        w-=1
    result = dict(wait_s=min(w,int(cap_s)+1),first_safe_s=w,overflow=bool(w>cap_s),
                  method="abel" if w==upper else "abel+discrete",tail_start_s=upper,
                  certified_upper_nm=min(box.limit,_outer_sqrt(safe_bound,True)),intervals=box.intervals,
                  witness_wait_s=None,witness_time_s=None,witness_signs=None,
                  witness_lower_nm=None,witness_nm=None,peak_nm=None,peak_time_s=None)
    if witness is not None:
        stamp,signs,low = witness
        result.update(witness_wait_s=w-1,witness_time_s=stamp,witness_signs=signs,
                      witness_lower_nm=_outer_sqrt(low,False))
        if details:
            g = np.exp(-box.r*((w-1)+stamp))@box.b
            corner = box.A+np.asarray(signs)*box.e
            result["witness_nm"] = float(np.linalg.norm(g@corner))
    if details:
        result["peak_nm"],result["peak_time_s"] = box.peak(w,t)
    return result


def floor_wait(m,rates,coeff,times=None,*,limit_nm=1.,cap_s=1800,mechanical=.05):
    """Fast integer-only form. Returns cap_s+1 when release is unavailable."""
    return mechanical_floor(m,rates,coeff,times,limit_nm=limit_nm,cap_s=cap_s,
                            mechanical=mechanical,details=False)["wait_s"]


def modal_state(m,terminal_rise_K):
    """Use only if the terminal modal state was not already retained."""
    C = np.asarray(m["n"].C,float)
    x = np.asarray(terminal_rise_K,float)
    if x.shape!=C.shape or not np.isfinite(x).all() or np.any(C<=0):
        raise ValueError("Check terminal node rises and heat capacities")
    return np.asarray(m["U"],float).T@(C*x)


def corner_condition(m, *, entry_error=0.):
    """Sufficient structural checks for the ideal 2N-tick identifiability proof.

    Assumes nonnegative terminal heat, a known bias-removing cold baseline,
    known carried 1 Hz lags, exact readings and zero further input. This checks
    the supplied eigensystem only. It does not certify numerical conditioning.
    """
    r,U = np.asarray(m["r"],float),np.asarray(m["U"],float)
    ids = np.asarray(m["ids"])
    if (r.ndim!=1 or not len(r) or U.shape!=(len(r),len(r))
            or not np.isfinite(r).all() or not np.isfinite(U).all()
            or ids.ndim!=1 or ids.dtype.kind not in "iu" or not 1<=len(ids)<=4
            or ids.min()<0 or ids.max()>=len(r) or not np.all(r>0)
            or not np.isfinite(entry_error) or entry_error<0):
        raise ValueError("Check nominal rates, mode matrix and observed corner IDs")
    smallest = U[:,r.argmin()]
    distinct = np.unique(r).size==len(r)
    positive = (smallest.min()>entry_error or smallest.max() < -entry_error)
    least = float(np.min(np.max(np.abs(U[ids]),axis=0)))
    visible = least > entry_error
    ok = bool(distinct and positive and visible)
    return dict(conditions_met=ok,identification_ticks=2*len(r) if ok else None,
                distinct_rates=bool(distinct),sign_definite_first=bool(positive),
                minimum_corner_loading=least,all_visible=bool(visible))


def recovery_bounds(four_s, empirical_s, floor_s, *, identification_ticks=None,
                    known_mechanics_s=None, certified_sensor_s=None):
    """Pair uncapped, finite integer waits on ONE history. Average outputs later.

    Omit identification_ticks unless the exact-observation assumptions hold.
    A certified_sensor_s must come from a uniformly valid, same-input policy.
    The empirical trigger is only a comparator and may release too early.
    """
    def valid(x):
        if x is None:
            return None
        if not math.isfinite(x) or x<0 or int(x)!=x:
            raise ValueError("Expected a nonnegative whole-second wait")
        return int(x)
    F,E,B = map(valid,(four_s,empirical_s,floor_s))
    I,K,G = map(valid,(identification_ticks,known_mechanics_s,certified_sensor_s))
    if None in (F,E,B) or F<B or (K is not None and K>B) or (G is not None and G<B):
        raise ValueError("Inconsistent floor, controller, or privileged waits")
    feasible = min(F,G) if G is not None else F
    ideal = min(feasible,max(I,B)) if I is not None else feasible
    return dict(gap_s=F-E,mechanical_vs_empirical_s=B-E,
                irreducible_vs_clairvoyant_s=None if K is None else B-K,
                thermometer_saving_lower_s=F-ideal,thermometer_saving_upper_s=F-B,
                constructive_saving_s=F-feasible,
                guaranteed_earliest_lower_s=B,guaranteed_earliest_upper_s=ideal,
                cannot_match_empirical_s=max(0,B-E))
