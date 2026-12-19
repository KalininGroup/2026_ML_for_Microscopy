"""Small exact model identities on handwritten matrix inputs. No data or RNG."""
import os
if __name__=="__main__":
    for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
                "MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
        os.environ[key]="1"
from dataclasses import replace
from pathlib import Path
from time import perf_counter,process_time
import sys
HERE = Path(__file__).resolve().parent
if __name__=="__main__":
    sys.path.insert(0,str(HERE))
    if not (HERE/"hybrid.py").is_file():
        sys.path.insert(1,str(HERE.parents[1]/"operationpilot"))
import numpy as np
import hybrid
from slope import Rate
import remedy15 as r


def fixture(n):
    H = np.arange(268.)
    F = np.zeros((268,3,3))
    F[:,0,0] = .03*H
    F[:,1,1] = .01*H
    F[:,2,0] = .002*H
    F[:,2,2] = .003*H
    signs = np.tile([-1.,1.],50)
    curves = signs[:,None]*np.clip((H[None,:]-115.)/35.,0.,1.)
    bundle = np.zeros((268,3)),F,(curves,np.full((100,5),-np.log(500.))),False
    centers = [84.,174.5,236.5][:n]
    positions = np.array([[.25,-.5,.03],[1.,-.5,4.],[2.,-.4,8.]])[:n]
    rates = []
    for j,t in enumerate(centers):
        ticks = np.arange(int(t)-1,int(t)+3)
        weights = np.array([-.25,-.25,.25,.25])
        rates.append(Rate(t,[89,179,241][j],[.001,.09,.08][j],.0006,
                    np.array([.0005,0.,.0001]),np.zeros((4,2)),ticks,weights))
    start = 181 if n==2 else 243
    return bundle,centers,positions,np.arange(start,start+21),list(range(n)),rates


def direct(args, method):
    """Dense likelihood reference, explicitly forming all 500 residual vectors."""
    bundle,centers,_,ticks,ordinal,rates = args
    J,V,b,sel,A,lp = r._system(*args)
    models,_ = r._models(method,centers,ordinal,rates)
    Y = np.repeat(b[:,None],A.shape[1],axis=1)
    Y[sel] -= A
    logmass,solutions = [],[]
    for m,C in models:
        S = V.copy()
        S[np.ix_(sel,sel)] += C
        assert np.linalg.eigvalsh(C).min() > -1.e-9
        L = np.linalg.cholesky(S)
        z = np.linalg.solve(L,Y)
        logmass.append(np.log(m)+lp.ravel()-np.log(L.diagonal()).sum()-.5*(z*z).sum(0))
        solutions.append(np.linalg.solve(L.T,z))
    logmass = np.asarray(logmass)
    mass = np.exp(logmass-logmass.max())
    mass /= mass.sum()
    y = sum(s@w for w,s in zip(mass,solutions))
    mu,F,(curves,_),_ = bundle
    value = mu[ticks]+F[ticks]@(J.T@y)
    value[:,2] += mass.sum(0).reshape(lp.shape).sum(1)@curves[:,ticks]
    return value


def check():
    if not __debug__:
        raise RuntimeError("checks require assertions")
    K,_ = r._kernel(2.,3.)
    assert abs(K-6*r.SPEED_SD**2-28*r.DIFFUSION/6)<1.e-12
    for n in (2,3):
        args = fixture(n)
        bundle,t,z,ticks,ordinal,rates = args
        historical = hybrid.update(*args,method="hybrid")
        assert np.max(abs(r.update(*args,method="legacy")-historical))<1.e-11
        coupled,_ = r._models("integrated",t,ordinal,rates)
        free,_ = r._models("uncoupled",t,ordinal,rates)
        assert len(coupled)==len(free) and abs(sum(m for m,_ in coupled)-1.)<1.e-12
        assert any(abs(C[:n,n:]).max()>.01 for m,C in coupled)
        for (m,C),(w,B) in zip(coupled,free):
            assert m==w and np.array_equal(C[:n,:n],B[:n,:n])
            assert np.array_equal(C[n:,n:],B[n:,n:]) and not B[:n,n:].any()
            assert not C[0].any()
        elapsed=[]
        for method in r.KERNEL_METHODS:
            status = {}
            before=perf_counter()
            value = r.update(*args,method=method,report=status)
            elapsed.append((perf_counter()-before)*1000)
            assert np.max(abs(value-direct(args,method)))<1.e-9
            assert abs(sum(status["motion_mass"].values())-1)<1.e-12
            assert abs(status["marker_displacement_nm"][0])<1.e-9
            reflected = [replace(s,value=-s.value) for s in rates]
            other = r.update(bundle,t,-z,ticks,ordinal,reflected,method=method)
            assert np.max(abs(value+other))<1.e-9
        level = z.copy()
        level[1:,2] += 100.
        opposite = [rates[0]]+[replace(a,value=-a.value) for a in rates[1:]]
        xy = r.update(*args,method="xy_only")
        shifted = r.update(bundle,t,level,ticks,ordinal,opposite,method="xy_only")
        assert np.array_equal(xy,shifted)
        for invalid in (replace(rates[-1],release=int(ticks[0])+1),
                        replace(rates[-1],weights=np.zeros(4))):
            try:
                r.update(*args[:-1],rates[:-1]+[invalid])
            except ValueError:
                pass
            else:
                raise AssertionError("bad chronological or contrast input")
        print("PASS",n,"markers",len(coupled),"components, illustrative ms",
              [round(x,3) for x in elapsed])
    print("PASS signed reflection, no early rates, matched marginals, legacy parity, dense likelihood, XY invariance")


if __name__=="__main__":
    def forbidden(*args,**kwargs):
        raise AssertionError("handwritten fixtures only")
    np.load = np.random.default_rng = np.random.SeedSequence = forbidden
    start = process_time()
    check()
    print("Algebra CPU seconds after imports",round(process_time()-start,4))
