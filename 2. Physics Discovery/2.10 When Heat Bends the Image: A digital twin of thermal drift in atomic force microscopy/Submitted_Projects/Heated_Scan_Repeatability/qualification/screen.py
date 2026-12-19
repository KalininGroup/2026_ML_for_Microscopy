"""Necessary thermal checks only. No release or displacement prediction.

Use inspect(attach(physics, rows), error_K=.003), with rows yielding the
integer tick, heater rise in K, and four baseline-subtracted readings in K.
Each tick includes all available readings through that instant only.
"""
from math import exp, isfinite

LABEL = ("SW","SE","NW","NE")
LAG = (1.2,1.9,2.6,3.3)
ALPHA = tuple(exp(-1/t) for t in LAG)
DEFAULT = (.95, 1.05)
FIRST = ((.040822,.049434),(.015010,.018274),(.019152,.023302),(.007920,.009684))


def attach(physics, rows, rates=DEFAULT):
    """Add nominal lagged endpoints from the fixed graph using local NumPy."""
    import numpy as np
    net = physics.apparatus()
    lam,U,b = physics.modes(net)
    if tuple(physics.CORNERS.values())!=(0,8,27,35) or tuple(physics.LAG)!=LAG:
        raise ValueError("Recompute the gate for a different thermometer layout")
    r = np.asarray(rates, float)[:,None]
    h = r*lam
    decay = np.exp(-h)
    w1 = (h + np.expm1(-h))/h**2
    w0 = -np.expm1(-h)/h-w1
    a = np.asarray(ALPHA)
    state = np.zeros_like(h)
    lag = np.zeros((len(rates),4))
    last = 0.
    for t, u, y in rows:
        u = float(u)
        if t:
            state = decay*state + r*b*(w0*last+w1*u)
            lag = a*lag+(1.-a)*(state@U[[0,8,27,35]].T)
        yield t, u, y, lag
        last = u


def inspect(rows, *, error_K, rates=DEFAULT, pad_K=1.e-8):
    """Stop at the first inconsistency. Inputs with gaps are unsupported.

    rows = iterable of (tick, command, measured four, nominal fours by rate).
    Supply lagged readings above a supported cold baseline. Use the same
    rate grid for attach and inspect. pad_K is per forecast tick, not a
    formally certified rounding estimate. Raises ValueError on invalid input.
    """
    if (not isfinite(error_K) or error_K<0 or not isfinite(pad_K) or pad_K<0
            or len(rates)<2 or rates[0]!=.95 or rates[-1]!=1.05
            or not all(a<b for a,b in zip(rates,rates[1:]))):
        raise ValueError("Need a complete positive rate grid and finite error bounds")
    live = set(range(len(rates)-1))
    removed = {}
    M = [0.]*4
    Z = [[0.]*4 for _ in rates]
    mini = [[(0.,0)]*4 for _ in live]
    maxi = [[(0.,0)]*4 for _ in live]
    prev = None
    peak = 0.
    e = float(error_K)+1.e-12
    for n,(t,u,y,f) in enumerate(rows):
        y = tuple(map(float,y))
        if (n!=t or not isfinite(u) or u<0 or (not n and u!=0) or len(y)!=4
            or not all(map(isfinite,y)) or len(f)!=len(rates)
            or any(len(row)!=4 or not all(map(isfinite,row)) for row in f)):
            raise ValueError("Require a complete finite 1 Hz trace from tick zero")
        peak = max(peak,u)
        for c,(name,a) in enumerate(zip(LABEL,ALPHA)):
            reason = None
            if not n and abs(y[c])>e:
                reason = "cold baseline"
            elif n==1 and not (FIRST[c][0]*u-e<=y[c]<=FIRST[c][1]*u+e):
                reason = "first heating increment"
            elif n:
                v = y[c]-a*prev[c]
                if y[c]<-e or v<-(1+a)*e:
                    reason = "negative lag innovation"
                elif v>(1-a)*1.05*peak+(1+a)*e:
                    reason = "above passive limit"
            if reason:
                return dict(status="contradiction",tick=n,probe=name,reason=reason)
        prev = y
        if n==0:
            continue
        for c in range(4):
            M[c] += y[c]
            for i,z in enumerate(Z):
                z[c] += float(f[i][c])
        for i in sorted(live):
            for c,name in enumerate(LABEL):
                low, high = Z[i][c]-n*pad_K,Z[i+1][c]+n*pad_K
                upper = M[c]-1.05*high-n*e
                lower = M[c]-.95*low+n*e
                smallest,s = mini[i][c]
                largest,k = maxi[i][c]
                if upper>smallest or lower<largest:
                    hot = upper>smallest
                    removed[i] = dict(probe=name,first=1+(s if hot else k),last=n,
                                      direction="high" if hot else "low")
                    live.remove(i)
                    break
                mini[i][c] = min(mini[i][c], (M[c]-1.05*low-n*e,n))
                maxi[i][c] = max(maxi[i][c], (M[c]-.95*high+n*e,n))
        if not live:
            return dict(status="contradiction",tick=n,reason="no shared rate",windows=removed)
    if prev is None or n==0 or peak==0:
        return dict(status="unsupported",reason="no heating observed")
    return dict(status="uncontradicted",tick=n,
                bins=[(rates[i],rates[i+1]) for i in sorted(live)])
