"""Small deterministic arithmetic checks using only the supplied model source.

No outcome files, random inputs, controller or instrument. Run with python -IB.
Optional first argument is the directory containing the original physics.py.
"""
import sys
from pathlib import Path
import numpy as np
from scipy.linalg import expm


HERE=Path(__file__).resolve().parent
SOURCE=(Path(sys.argv[1]) if len(sys.argv)>1 else
        HERE.parents[2]/"Thermal-Drift-06"/"entry"/"twin"/"replay"/"software")
sys.path[:0]=[str(HERE),str(SOURCE)]
import physics as model
import reset_bound as rb


def first_supported(func, tol):
    lo,hi=-1,3600
    assert func(hi)<=tol
    while hi-lo>1:
        m=(lo+hi)//2
        if func(m)<=tol:
            hi=m
        else:
            lo=m
    assert func(hi)<=tol and (hi==0 or func(hi-1)>tol)
    return hi


def verify():
    net=model.apparatus()
    r,U,b=model.modes(net)
    ids=np.array(list(model.CORNERS.values()))
    A=-net.H/net.C[:,None]
    assert len(r)==40 and np.allclose(U.T@(net.C[:,None]*U),np.eye(40),atol=1.e-12)
    times=96+1.25*np.arange(128)[:,None]+1.05*(np.arange(128)[None,:]+.5)/128
    t0=float(times.min())
    assert t0==96.0041015625 and times.max()==255.7958984375
    print("slow times (s)",1/r[:4])
    print("motion / largest raw corner (nm/K)",
          np.linalg.norm(U.T@net.P,axis=1)[:3]/np.max(np.abs(U[ids,:3]),axis=0))
    gain=rb.stage_sensor_factors(net,r,U,ids,model.LAG,t0)
    print("stage per-corner bounds",gain)
    f=gain["upper_nm_per_K"]
    assert 49.39265<gain["slow_lower_nm_per_K"][-1]<=f[-1]<49.393
    assert np.all(gain["slow_lower_nm_per_K"]<=f+1.e-10)
    # Verify the continuous carry of the four sensor filters by matrix powers.
    E=expm(A)
    alpha=np.exp(-1/model.LAG)
    F=np.zeros((44,44))
    F[:40,:40]=E
    F[40:,40:]=np.diag(alpha)
    F[40:,:40]=(1-alpha[:,None])*E[ids]
    for secs in (1,24,72,329):
        folded=rb.lag_kernel(net.C,r,U,ids,model.LAG,secs)
        direct=np.linalg.matrix_power(F,secs)
        assert np.max(np.abs(folded-direct[40:,:40]))<1.e-11
    # These are the declared programme knots from example_inputs.py.
    for stop,one,indef,ne,four in [
            (112,[471,259,174],[472,262,179],[474,269,188],[474,268,187]),
            (160,[544,329,243],[544,331,245],[546,338,255],[546,337,254])]:
        programme=np.array([[0,0],[48,10],[stop,10],[stop+72,0],[256,0]],float)
        # Only deterministic model evaluations at its 1 Hz thermometer ticks.
        T=model.exact(net,programme,np.arange(257))
        x=T[-1]
        a=rb.modal_amplitudes(net,U,x)
        proof=rb.certified_peaks(r,a,t0)
        peak=rb.timed_peaks(r,a,0,times)
        print("hold ends at",stop,"s")
        print("sign test",rb.norm_sign_terms(r,a,t0))
        print("prefix bound",rb.modal_tail(r,a,t0))
        print("continuous",proof)
        print("sampled",peak)
        assert proof["norm_monotone"] and proof["axis_tight"].all()
        assert not peak["fallback"] and peak["evaluated_pixels"]<=8
        assert np.max(np.abs(peak["axis_signed_nm"])-proof["axis_nm"])<1.e-10
        # Independent unreduced state transition at the few candidate extrema.
        for t in np.unique(np.r_[t0,times.max(),peak["axis_times_s"],t0+329]):
            assert np.max(np.abs((expm(A*t)@x)@net.P-rb.displacement(r,a,t)))<1.e-9
        # Check the full norm bound at the analytic dwell thresholds and one second before.
        m=model.readings(T,list(model.CORNERS))[-1]-model.BIAS
        z=U.T@(net.C*x)
        # Nonincreasing raw corners and carried readings justify binary search.
        assert np.all(np.cumsum(U[ids]*z*r,axis=1)>0) and np.all(m>=x[ids])
        def sensors(w):
            if not w:
                return m
            return alpha**w*m+rb.lag_kernel(net.C,r,U,ids,model.LAG,w)@x
        print("unheated terminal corner rises (K)",m)
        full_k=rb.thermal_wait(net,r,U,x,ids,model.LAG,m,.1)
        full_xyz=rb.minimum_wait(r,a,0.,1.)
        assert (full_k,full_xyz)==((440,355) if stop==112 else (514,425))
        for horizon in (full_k-1,full_k):
            T0=rb.thermal_memory(net,r,U,x,ids,model.LAG,m,horizon)
            assert (T0["upper_K"]<=.1)==(horizon==full_k)
            y1=np.linalg.matrix_power(F,horizon)@np.r_[x,m]
            assert np.max(abs(np.r_[T0["nodes_K"],T0["filters_K"]]-y1))<1.e-10
        assert np.linalg.norm(rb.displacement(r,a,full_xyz-1))>1.
        assert rb.modal_tail(r,a,full_xyz)[0]<=1.
        print("whole cycle 0.1 K, whole cycle 1 nm waits",full_k,full_xyz)
        start=rb.thermal_memory(net,r,U,x,ids,model.LAG,m,one[1])
        assert np.argmax(start["nodes_K"])==model.MOUNT
        print("at 1 nm raster wait: restart maximum K, displacement nm",
              start["upper_K"],np.linalg.norm(start["nodes_K"]@net.P))
        for delay in (0,one[1]):
            samples=rb.displacement(r,a,delay+np.array([t0,t0+80,times.max()]))
            velocity=rb.certified_peaks(r,-r[:,None]*a,delay+t0)
            assert velocity["norm_monotone"]
            print("  extra wait",delay,"XYZ at first, first+80 s, last",samples)
            print("  maximum rate discrepancy",velocity["norm_nm"])
        for i,tol in enumerate((.2,1.,2.)):
            w=rb.minimum_wait(r,a,t0,tol)
            steady=rb.repeated_wait(r,a,t0,256,tol)
            assert (w,steady)==(one[i],indef[i])
            actual=lambda s:float(np.linalg.norm(rb.displacement(r,a,t0+s)))
            assert actual(w)<=tol<actual(w-1)
            assert rb.repeated_tail(r,a,t0,256,steady)[0]<=tol
            assert rb.repeated_tail(r,a,t0,256,steady-1)[0]>tol
            prefix=first_supported(lambda s:rb.modal_tail(r,a,t0+s)[0],tol)
            triangle=first_supported(lambda s:np.linalg.norm(a,axis=1)@np.exp(-r*(s+t0)),tol)
            only_ne=first_supported(lambda s:49.393*sensors(s)[-1],tol)
            all_four=first_supported(lambda s:rb.update_stage_bound(f,sensors(s)),tol)
            assert prefix==w and only_ne==ne[i] and all_four==four[i]
            print(f"  tol={tol} one={w} prev={actual(w-1):.9f} now={actual(w):.9f} "
                  f"triangle={triangle} prefix={prefix} periodic={steady} "
                  f"periodic_at_one={rb.repeated_tail(r,a,t0,256,w)[0]:.9f} "
                  f"NE={only_ne} four={all_four}")
            for s in (0,w-1,w,steady,only_ne,all_four):
                value=actual(s)
                sensor=rb.update_stage_bound(f,sensors(s))
                unknown=rb.sensor_factors(net,r,U,ids,model.LAG,s+256-stop-72,t0)
                assert value<=sensor+1.e-10
                assert value<=rb.sensor_bound(unknown,sensors(s))+1.e-10
    print("PASS. Deterministic algebra and input-clock checks only.")


if __name__=="__main__":
    verify()
