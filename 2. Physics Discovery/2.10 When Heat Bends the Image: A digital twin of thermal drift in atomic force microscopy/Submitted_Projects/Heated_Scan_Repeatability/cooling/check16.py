"""Analytical identities and manufactured exponential sequences only.

No heater simulation, data, fit, outcomes or controller imports. The Python
path can optionally be supplied as two directories (physics, reset15).
"""
from pathlib import Path
import sys
from time import perf_counter
import numpy as np


ROOT=Path(__file__).resolve().parent
MODEL=ROOT.parents[2]/"Thermal-Drift-06"/"entry"/"twin"/"replay"/"software"
RESET=ROOT.parent/"reset15"
sys.path[:0]=[str(ROOT),str(sys.argv[1] if len(sys.argv)>1 else MODEL),
              str(sys.argv[2] if len(sys.argv)>2 else RESET)]
import physics
import robust_bound
import guard16


def fixture(g, U, ids, b, rate, age=0):
    # The geometric coefficients here are analytical fixtures. They are
    # deliberately assigned directly, not obtained by running a heater.
    level=np.sign(b[:5])*np.array([1.,.15,.04,.002,.001])
    level*=np.exp(-rate*g.rates[:5]*age)
    w=np.arange(len(g.decay))
    beta=np.exp(-rate*g.rates[:5])
    a=g.lag
    Z=level*np.exp(-rate*w[:,None]*g.rates[:5])
    raw=Z@U[ids,:5].T
    initial=raw[0]*1.07
    ratio=(beta**w[:,None,None]-a[None,:,None]**w[:,None,None])/(beta[None,None,:]-a[None,:,None])
    weights=U[ids,:5]*level*beta*(1-a[:,None])
    filtered=np.einsum("ncj,cj->nc",ratio,weights)+a**w[:,None]*initial
    assert np.allclose(filtered[1:],filtered[:-1]*a+(1-a)*raw[1:],rtol=1.e-11,atol=1.e-14)
    baseline=np.array([.041,-.052,.033,-.02])
    # This triangle is only an envelope for the assigned coefficients.
    knots=[[0.,0.],[1.,5.],[3.,0.]]
    if age:
        knots.append([3.+age,0.])
    return np.asarray(knots),filtered+baseline,baseline,Z


def verify():
    net=physics.apparatus()
    r,U,b=physics.modes(net)
    D,A=robust_bound.six_loads(net)
    ids=list(physics.CORNERS.values())
    nominal=dict(n=net,r=r,U=U,ids=ids,D=D,A=A)
    # Isolate the new bound. No earlier per-probe rule in this comparison.
    g=guard16.prepare(nominal)
    elapsed=[]
    for rate,age in ((.95,0),(1.,0),(1.05,0),(1.,17)):
        knots,y,base,Z=fixture(g,U,ids,b,rate,age)
        cap=guard16.command_caps(g,knots)
        assert np.all(np.abs(Z)<=g.decay[:,:5]*cap[:5]+1.e-15)
        start=perf_counter()
        curve=guard16.predict(g,knots,y,base)
        elapsed.append(1000*(perf_counter()-start))
        out=guard16.predict(g,knots,y,base,details=True)
        assert not out["conflict"].any()
        assert np.allclose(curve,out["guard"],rtol=1.e-12,atol=1.e-12)
        assert np.all(np.diff(curve)<=1.e-10)
        assert np.all(out["state_lo"]<=Z[:,:4]+1.e-11)
        assert np.all(out["state_hi"]>=Z[:,:4]-1.e-11)
        assert np.max(out["rate_lo"])<=rate<=np.min(out["rate_hi"])
        assert out["rate_hi"][300]-out["rate_lo"][300]<.0001
        print("assigned rate",rate,"ambient age",age,"at tick 300",
              "%.9f .. %.9f"%(out["rate_lo"][300],out["rate_hi"][300]))
        # No later sensor entries are allowed to affect an earlier decision.
        for stop in (1,2,3,9,33,65,129,201,512):
            prefix=guard16.predict(g,knots,y[:stop],base,details=True)
            for key in ("modal","guard","rate_lo","rate_hi","state_lo","state_hi"):
                assert np.allclose(prefix[key],out[key][:stop],rtol=1.e-10,atol=1.e-10),key
        corrupted=y.copy()
        corrupted[129:]=np.nan
        flagged=guard16.predict(g,knots,corrupted,base)
        assert np.allclose(flagged[:129],curve[:129]) and np.isinf(flagged[129:]).all()
        # Synthetic, simultaneous, bounded alternating readout errors.
        signs=(-1.)**(np.arange(len(y))[:,None]+np.arange(4))
        alt=guard16.predict(g,knots,y+1.e-7*signs,base,error_K=1.e-7,details=True)
        assert not alt["conflict"].any()
        assert np.all(alt["state_lo"]<=Z[:,:4]+1.e-11)
        assert np.all(alt["state_hi"]>=Z[:,:4]-1.e-11)
        assert np.max(alt["rate_lo"])<=rate<=np.min(alt["rate_hi"])
        # Arbitrary allowed coefficient signs and both ends of the window.
        for t in (g.first,g.first+80.,255.7958984375):
            x=(Z*np.exp(-rate*r[:5]*t))@(U[:,:5].T@D)
            for s in (-1.,1.):
                loads=A*(1+.05*s*(-1.)**np.arange(18).reshape(6,3))
                truth=np.linalg.norm(x@loads,axis=1)
                assert np.all(truth<=curve+1.e-11)
                assert np.all(truth<=alt["guard"]+1.e-11)
    # Check the literal no-rise and positive-error cases with fallback enabled.
    gx=guard16.prepare(dict(nominal,box=[312.911,62.399,312.112,54.865]))
    zero=guard16.predict(gx,[[0,0],[1,0]],np.tile(base,(3,1)),base,details=True)
    assert np.isfinite(zero["probe"]).all() and np.max(zero["guard"])<1.e-7
    assert not zero["conflict"].any()
    print("Elapsed milliseconds for 1,801 ticks, diagnostics off",np.round(elapsed,3))
    print("PASS: algebraic interval containment, causality and fixed perturbation checks.")


if __name__=="__main__":
    verify()
