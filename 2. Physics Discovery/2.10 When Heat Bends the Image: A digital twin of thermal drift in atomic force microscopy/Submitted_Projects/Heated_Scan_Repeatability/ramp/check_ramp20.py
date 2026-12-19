"""Owner-side algebra checks. No trial records, labels, random data or files.

Import this module from the same directory as ramp20, then call check(m).
An already prepared g = ramp20.prepare(m) can optionally be supplied.
"""
import numpy as np
from scipy.linalg import expm
import ramp20 as R


def _direct(net,r,gain):
    # Independent augmented 1 s map in physical coordinates. Propagates
    # (40 temperatures, ramp level, 1) without nominal eigenvectors.
    A = np.zeros((42,42))
    A[:40,:40] = -r*net.H/net.C[:,None]
    A[:36,40] = r*net.S[:36]*gain/net.C[:36]
    A[40,41] = .5
    step = expm(A)
    state = np.zeros(42)
    state[41] = 1.
    alpha = np.exp(-1./np.array([1.2,1.9,2.6,3.3]))
    reading = np.zeros(4)
    values = []
    for _ in range(20):
        state = step@state
        reading = alpha*reading+(1.-alpha)*state[[0,8,27,35]]
        values.append(reading)
    return np.array(values)


def _supports(pack,x,j,theta):
    lo = pack.base_lo[j]+theta*pack.sl[j]
    hi = pack.base_hi[j]+theta*pack.sh[j]
    assert np.all(x>=np.maximum(lo,pack.lo[j])-1.e-9)
    assert np.all(x<=np.minimum(hi,pack.hi[j])+1.e-9)


def check(m,g=None):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    if g is None:
        g = R.prepare(m)
    if g.W is not None:
        assert np.max(abs(g.W).sum(axis=1))<=1.+1.e-12
        for t,W in enumerate(g.W.reshape(20,12,80),1):
            assert not W[:,4*t:].any()
    alt=np.where(np.arange(36)%2,.95,1.05)
    examples=[]
    for r,source in [(.95,np.full(36,.95)), (1.05,np.full(36,1.05)),
                     (1.,np.ones(36)),(.95625,alt),(1.03125,2.-alt)]:
        x = _direct(m["n"],r,source)
        A,_ = R._response(m["r"],m["U"],m["n"].S,[r])
        assert np.max(abs(A[0]@source-x.ravel()))<1.e-9
        j=max(0,min(len(g.rates)-2,int(np.searchsorted(g.rates,r))-1))
        f=(r-g.rates[j])/(g.rates[j+1]-g.rates[j])
        _supports(g.common,x.ravel(),j,f)
        if g.W is not None:
            _supports(g.signed,g.W@x.ravel(),j,f)
        examples.append(x)
    low,high = examples[:2]
    assert np.max(abs(low.ravel()-g.point_lo))<1.e-9
    assert np.max(abs(high.ravel()-g.point_hi))<1.e-9
    assert np.all(low[0] >= np.array([20.411,7.505,9.576,3.960])/1000)
    assert np.all(high[0] <= np.array([24.717,9.137,11.651,4.842])/1000)
    signals = np.asarray(examples)
    signs = np.where(np.arange(80).reshape(20,4)%3,1.,-1.)
    for e in (.001,.003):
        batch = np.stack((signals-e,signals+e,signals+e*signs))
        ans = R.predict(g,batch,error_K=e)
        assert all(v.shape==(3,5) and (v==21).all() for v in ans.values())
    # Handwritten diagnostic changes only. The first 8 readings are clean.
    changed=signals[2].copy()
    changed[8,0] = -1.
    ans=R.predict(g,changed)
    assert ans==dict(point=9,common=9,signed=9)
    changed[8,0] = np.nan
    assert R.predict(g,changed)==ans
    for n in (1,8,9,13):
        assert R.predict(g,changed[:n])=={k:t if t<=n else 21 for k,t in ans.items()}
    # A deliberately contradictory fixed-clock prefix can be made from
    # per-reading extrema. All its rows pass the pointwise comparator.
    hybrid = low.copy()
    hybrid[1::2] = high[1::2]
    result = R.predict(g,hybrid,error_K=.001)
    assert result["point"]==21 and result["signed"]<=result["common"]<21
    for n in (1,2,4,7,12,19):
        trunc = R.predict(g,hybrid[:n],error_K=.001)
        assert trunc=={k:v if v<=n else 21 for k,v in result.items()}
    report = dict(prefix=True,independent_42_state_map=True,
                  bounds=True,lp_proposals=int(g.solved),extrema_fixture=result)
    print("ramp20 PASS", report)
    return report
