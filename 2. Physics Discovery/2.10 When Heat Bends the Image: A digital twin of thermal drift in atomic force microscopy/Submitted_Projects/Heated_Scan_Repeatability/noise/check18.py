"""Fixed algebraic identities for the coordinator to check, no bank imports.

python3 -IB check18.py [directory-containing-physics.py directory-containing-robust_bound.py]
"""
import sys
from pathlib import Path
from time import perf_counter
import numpy as np

ROOT=Path(__file__).resolve().parent
SOFTWARE=ROOT.parents[2]/"Thermal-Drift-06"/"entry"/"twin"/"replay"/"software"
sys.path[:0]=[str(ROOT),str(sys.argv[1] if len(sys.argv)>1 else SOFTWARE),
              str(sys.argv[2] if len(sys.argv)>2 else ROOT.parent/"reset15")]
import physics
import robust_bound
import lag18


def algebra(g,U,ids,scale,sign):
    # Triangle, no plateau. Independent slope-jump formula for the Laplace
    # integral of the fixed triangular basis. No generated heater cases.
    t1,t2,tail,H=37.,60.,12.,8.
    knots=np.array([[0.,0.],[t1,H],[t1+t2,0.],[t1+t2+tail,0.]])
    source=1+sign*.05*(-1.)**np.arange(g.sites.shape[1])
    lam=g.rates*scale
    z=(g.sites@source)*H*scale*np.exp(-lam*tail)/lam**2*(
        -np.expm1(-lam*t2)/t2+np.exp(-lam*t2)*np.expm1(-lam*t1)/t1)
    # Hand-constructed filter state at tick zero. Its value cancels exactly
    # from the signed observer, so the older single-probe fallback is disabled.
    w=np.arange(1801)
    alpha=np.exp(-1/np.array([1.2,1.9,2.6,3.3]))
    d=np.exp(-lam)
    G=np.empty((len(w),4,40))
    for c,a in enumerate(alpha):
        den=d-a
        ok=np.abs(den)>1.e-9
        G[:,c,ok]=(1-a)*d[ok]*(d[ok]**w[:,None]-a**w[:,None])/den[ok]
        G[:,c,~ok]=(1-a)*w[:,None]*d[~ok]**w[:,None]
    signal=np.einsum("tcj,cj->tc",G,U[ids]*z)+alpha**w[:,None]*np.array([.2,.3,.2,.35])
    unfiltered=(np.exp(-w[:,None]*lam)*z)@U[ids].T
    assert np.max(np.abs(signal[1:]-alpha*signal[:-1]-(1-alpha)*unfiltered[1:]))<1.e-10
    # The true response of the four modal coordinates and every signed
    # lagged contrast must be enclosed before any measurement margin.
    C,R,fast,epsc,epsr=lag18._thermal(g,knots)
    i=np.clip(np.searchsorted(g.clock,scale)-1,0,len(g.clock)-2)
    t=(scale-g.clock[i])/(g.clock[i+1]-g.clock[i])
    ref=(signal[list(lag18._AGE)]-alpha**np.array(lag18._AGE)[:,None]*signal[0]).ravel()
    assert np.all(np.abs(((1-t)*R[i]+t*R[i+1])@source-ref)<=epsr)
    assert np.all(np.abs(((1-t)*C[i]+t*C[i+1])@source-z[:4])<=epsc)
    assert np.all(np.abs(z[4:])<=fast+1.e-12)
    return knots,z,signal


def verify():
    net=physics.apparatus()
    r,U,_=physics.modes(net)
    ids=list(physics.CORNERS.values())
    D,A=robust_bound.six_loads(net)
    m=dict(n=net,r=r,U=U,D=D,A=A,ids=ids)
    g=lag18.prepare(m)
    baseline=np.array([.041,-.052,.033,-.021])
    times=np.arange(1801)
    for rate,sign,err in ((.95,-1,.003),(.996875,1,.001),(1.05,1,.003)):
        knots,z,y=algebra(g,U,ids,rate,sign)
        data=y+baseline+err*(-1.)**(times[:,None]+np.arange(4))
        tic=perf_counter()
        out=lag18.predict(g,knots,data,baseline,err,details=True)
        elapsed=1.e3*(perf_counter()-tic)
        assert not np.any(out["conflict"])
        assert np.all(out["rate_lo"]<=rate+1.e-9)
        assert np.all(out["rate_hi"]>=rate-1.e-9)
        assert np.all(np.diff(out["guard"])<=1.e-9)
        for exposure in (g.first,g.first+80.,255.7958984375):
            contrasts=(np.exp(-rate*(times[:,None]+exposure)*r)*z)@(U.T@D)
            # A box support calculation on the prescribed algebraic fixture.
            peak=np.linalg.norm(np.abs(contrasts@A)+np.abs(contrasts)@(.05*np.abs(A)),axis=1)
            assert np.all(out["guard"]>=peak-1.e-9)
        for n in (1,5,6,16,66,111,240,281):
            p=lag18.predict(g,knots,data[:n],baseline,err)
            assert np.allclose(p,out["guard"][:n],rtol=1.e-10,atol=1.e-10)
        modified=data.copy()
        modified[100:]=np.nan
        p=lag18.predict(g,knots,modified,baseline,err)
        assert np.array_equal(p[:100],out["guard"][:100]) and np.isinf(p[100:]).all()
        print("assigned",rate,"enclosure at 280 s",out["rate_lo"][280],out["rate_hi"][280],
              "ms",round(elapsed,3))
    print("PASS. Manufactured geometric-sequence and deterministic support checks only.")


if __name__=="__main__":
    verify()
