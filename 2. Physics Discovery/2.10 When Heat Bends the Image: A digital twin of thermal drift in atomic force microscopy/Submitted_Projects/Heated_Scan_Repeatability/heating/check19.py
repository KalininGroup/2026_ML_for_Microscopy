"""Deterministic algebraic fixture for the coordinator, no data or experiment imports.

python3 -IB check19.py [directory-containing-physics.py directory-containing-robust_bound.py]
"""
from pathlib import Path
from time import perf_counter
import sys
import numpy as np

ROOT=Path(__file__).resolve().parent
MODEL=ROOT.parents[2]/"Thermal-Drift-06"/"entry"/"twin"/"replay"/"software"
sys.path[:0]=[str(ROOT),str(sys.argv[1] if len(sys.argv)>1 else MODEL),
              str(sys.argv[2] if len(sys.argv)>2 else ROOT.parent/"reset15")]
import physics
import robust_bound
import lag19


def manufacture(g,U,rate,sign,error):
    # A triangular basis with a noninteger apex, evaluated by its three
    # separate slope-jump integrals, not the candidate response recursion.
    H=109
    pulse=np.array([[0.,0.],[37.5,8.],[97.,0.],[float(H),0.]])
    coeff=1+sign*.05*(-1.)**np.arange(36)
    lam=rate*g.r
    times=np.arange(H+1)
    F=np.zeros((H+1,40))
    for tick,slope in ((0.,8/37.5),(37.5,-8/37.5-8/59.5),(97.,8/59.5)):
        x=np.maximum(0.,times-tick)[:,None]*lam
        F+=slope*rate*(x+np.expm1(-x))/lam**2
    z0=F[-1]*(g.sites@coeff)
    raw=np.empty((H+1801,4))
    raw[:H]=(F[:-1]*(g.sites@coeff))@g.obs.T
    raw[H:]=(np.exp(-np.outer(np.arange(1801),lam))*z0)@g.obs.T
    y=np.zeros_like(raw)
    for j in range(1,len(y)):
        y[j]=g.alpha*y[j-1]+(1-g.alpha)*raw[j]
    # Check exact endpoint coefficients on a fixed, known analytical point.
    profile=lag19._profile(pulse)
    C,R=lag19._response(g,profile,rate)
    assert np.max(abs(C@coeff-z0[:4]))<2.e-9
    assert np.max(abs(R@coeff-y[:H+lag19._LOOK+1].ravel()))<2.e-9
    a,b=lag19._response(g,profile,.95)
    c,d=lag19._response(g,profile,1.05)
    t=(rate-.95)/.10
    assert np.all(np.abs(((1-t)*a+t*c-C)@coeff)<=g.cpad*.01+3.e-9)
    assert np.all(np.abs(((1-t)*b+t*d-R)@coeff)<=np.tile(g.ypad*.01+3.e-9,len(profile.t)))
    base=np.array([.042,-.051,.033,-.022])
    y+=base
    y[1:]+=error*(-1.)**(np.arange(1,len(y))[:,None]+np.arange(4))
    return pulse,z0,y,base,H


def check():
    net=physics.apparatus()
    r,U,_=physics.modes(net)
    D,A=robust_bound.six_loads(net)
    m=dict(n=net,r=r,U=U,D=D,A=A,ids=list(physics.CORNERS.values()))
    g=lag19.prepare(m)
    for rate,sign,e in ((.95,1,.003),(.996875,-1,.001),(1.05,-1,.003)):
        p,z,y,b,H=manufacture(g,U,rate,sign,e)
        start=perf_counter()
        o=lag19.predict(g,p,y,b,e,details=True)
        ms=1000*(perf_counter()-start)
        print("rate",rate,"mK",1000*e,"ms",round(ms,3),
              "enclosures",o["rate_lo"][[0,64]],o["rate_hi"][[0,64]])
        assert not o["conflict"].any()
        assert np.all(o["rate_lo"]<=rate+1.e-9)
        assert np.all(o["rate_hi"]>=rate-1.e-9)
        assert np.all(np.diff(o["guard"])<=1.e-8)
        for local in (lag19.FIRST,lag19.FIRST+80,255.7958984375):
            x=(np.exp(-np.outer(np.arange(1801)+local,r*rate))*z)@(U.T@D)
            worst=np.linalg.norm(np.abs(x@A)+.05*np.abs(x)@np.abs(A),axis=1)
            assert np.all(worst<=o["guard"]+1.e-9)
        if rate==.996875:
            for w in (0,63,64,150):
                before=lag19.predict(g,p,y[:H+1+w],b,e)
                assert np.allclose(before,o["guard"][:w+1],rtol=1.e-10,atol=1.e-10)
            changed=y.copy()
            changed[H+50:]=np.nan
            flagged=lag19.predict(g,p,changed,b,e)
            assert np.allclose(flagged[:50],o["guard"][:50])
            assert np.all(np.isinf(flagged[50:]))
            changed=y.copy()
            changed[5,1]=np.nan
            assert np.isinf(lag19.predict(g,p,changed,b,e)).all()
    print("PASS. Analytical triangular basis, sensor and source intervals, timing and prefix checks.")


if __name__=="__main__":
    check()
