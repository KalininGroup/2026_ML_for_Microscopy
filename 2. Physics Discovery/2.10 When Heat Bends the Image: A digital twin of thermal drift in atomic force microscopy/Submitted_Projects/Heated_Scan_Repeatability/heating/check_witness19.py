"""Lead-run, deterministic fixture only. No assessment files or random draws."""
import os
import sys
from pathlib import Path
from time import perf_counter,process_time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
if not (HERE/"floor16.py").is_file():
    sys.path.insert(1,str(HERE.parents[1]/"noise18"))
for key in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[key]="1"

import numpy as np
from scipy.signal import lfilter
import floor16
import rescan15
import witness19 as w


def check(m):
    if not __debug__:
        raise RuntimeError("keep assertions enabled")
    # A public artificial shape. Set its height algebraically to put one
    # whole-second decision just inside the threshold, with no labels.
    p=np.array([[0.,0.],[48.,10.],[112.,10.],[184.,0.],[256.,0.]])
    W,B=320,260
    r=m["r"]
    z=m["b"]*rescan15.terminal(p,r)
    g=(np.exp(-(B+w.FIRST)*r)*z)@(m["U"].T@m["D"])
    peak=np.linalg.norm(abs(g@m["A"])+.05*(abs(g)@abs(m["A"])))
    p[:,1]*=(1.-1.e-5)/peak
    z=m["b"]*rescan15.terminal(p,r)
    assert floor16.floor_wait(m,r,z)==B
    n=int(p[-1,0])+W+1
    # Independent lag recurrence on the nominal source.
    stage=np.interp(np.arange(n),*p.T)
    modes=rescan15.thermal(m["b"],r,stage)
    y=modes@m["U"][m["ids"]].T
    for j,lag in enumerate(w.LAGS):
        a=np.exp(-1/lag)
        y[:,j]=lfilter([1-a],[1,-a],y[:,j])
    source=np.ones(36)
    F,C,_=w._basis(m,p,n,1.)
    assert np.max(abs(F@source-y.ravel()))<1.e-9
    assert np.max(abs(C@source-z))<1.e-9
    # All source strengths up by 20 parts per million. Both entire histories
    # fit the same thermometer tube. Only the larger one fails at B.
    shifted=source+2.e-5
    assert w.verify(m,p,y,1.,source,B) is None
    tick=perf_counter()
    witness=w.verify(m,p,y,1.,shifted,B)
    seconds=perf_counter()-tick
    assert witness is not None and witness["witness_lower_nm"]>1.
    assert witness["constraints"]==4*n and witness["max_abs_error_K"]<=.001
    corrupt=y.copy()
    corrupt[21,1]+=.01
    assert w.verify(m,p,corrupt,1.,shifted,B) is None
    # The first activation and later complete prefix are both required.
    assert w.verify(m,p,y,1.,shifted,W) is None
    assert w.search(m,p,y,1.,source,B,max_lp=0)["lower_wait_s"]==B
    # Solver proposals are allowed to fail. Only accepted records are evidence.
    trial=w.search(m,p,y,1.,source,B,max_lp=3,max_verify=2,lp_time_s=.10)
    assert trial["lp_calls"]<=3 and trial["verify_calls"]<=2
    if trial["verified"]:
        rec=trial["witness"]
        assert rec==w.verify(m,p,y,rec["rate"],rec["source"],rec["wait_s"])
        assert trial["lower_wait_s"]==rec["wait_s"]+1>B
    else:
        assert trial["gain_s"]==0 and trial["witness"] is None
    print("PASS explicit nonzero lower bound, same full prefix, heating mismatch rejected")
    print("Independent verification seconds",seconds,"LP statuses",trial["lp_status"],
          "verified gain",trial["gain_s"],"search seconds",trial["wall_seconds"])
    return trial


if __name__=="__main__":
    def forbidden(*args,**kwargs):
        raise AssertionError("no random draws or files in this fixture")
    np.random.default_rng=np.random.SeedSequence=np.load=forbidden
    start=process_time()
    check(rescan15.setup())
    print("CPU seconds after imports",process_time()-start)
