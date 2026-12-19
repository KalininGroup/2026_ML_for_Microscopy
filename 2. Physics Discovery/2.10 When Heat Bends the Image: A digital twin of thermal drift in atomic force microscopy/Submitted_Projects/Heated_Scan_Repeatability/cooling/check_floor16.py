"""Handwritten matrix arithmetic only. No thermal simulator, histories or I/O."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS",
          "MKL_NUM_THREADS","BLIS_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[k]="1"
import sys
import math
from pathlib import Path
from itertools import product
from time import process_time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import floor16 as f


def fixture(rates):
    n = len(rates)
    return dict(r=np.asarray(rates,float),U=np.eye(n),D=np.eye(n,6),A=np.zeros((6,3)))


def check():
    start = process_time()
    m=fixture([.1])
    m["A"][0]=[3.,-4.,0.]
    x=f.mechanical_floor(m,m["r"],[1.],[0.,.25,1.5])
    assert x["wait_s"]==math.ceil(math.log(5.25)/.1)==17
    assert x["witness_lower_nm"]>1 and x["certified_upper_nm"]<=1
    assert abs(x["peak_nm"]-5.25*math.exp(-1.7)) < 1.e-13
    assert f.floor_wait(m,m["r"],[1.],[0.],cap_s=10)==11
    assert f.floor_wait(m,m["r"],[0.],[0.])==0
    assert f.floor_wait(m,m["r"],[1.],[0.],mechanical=0.,limit_nm=5.)==0

    # Independent entries at a cancellation. A common 5% gain would pass.
    m=fixture([.05,.2])
    m["A"][:2,:2]=[[1.,-1.],[1.,1.]]
    c=np.array([1.,-1.])
    y=f.mechanical_floor(m,m["r"],c,[0.],limit_nm=2.101)
    full=max(np.linalg.norm(c@(m["A"][:2,:2]+.05*np.reshape(s,(2,2))))
             for s in product((-1.,1.),repeat=4))
    assert y["wait_s"]==1 and abs(y["witness_nm"]-full)<1.e-13
    assert y["witness_lower_nm"]>2.101 and 1.05*np.linalg.norm(c@m["A"][:2])<2.101

    # Nonmonotone difference of two decays. Only the second sample at
    # wait 8 fails. A first-pixel test would miss the failure altogether.
    m["A"][:2]=[[1.,0.,0.],[1.,0.,0.]]
    B=lambda t: 1.05*math.exp(-.05*t)-.95*math.exp(-.2*t)
    L=(B(8.5)+max(B(8.),B(9.)))/2
    assert B(0.)<L and B(8.5)>L
    z=f.mechanical_floor(m,m["r"],c,[0.,.5],limit_nm=L)
    assert z["first_safe_s"]==9 and z["witness_time_s"]==.5
    assert z["method"]=="abel+discrete" and z["witness_lower_nm"]>L
    assert z["certified_upper_nm"]<=L and z["peak_nm"]<=L
    m.update(U=np.array([[1.,1.],[1.,-1.]])/np.sqrt(2.),ids=[0])
    assert f.corner_condition(m)["identification_ticks"]==4
    assert not f.corner_condition(m,entry_error=1.)["conditions_met"]
    assert not f.corner_condition(dict(m,r=np.array([.1,.1])))["conditions_met"]
    v=f.recovery_bounds(105,90,99,identification_ticks=80,known_mechanics_s=87)
    assert v["thermometer_saving_lower_s"]==v["thermometer_saving_upper_s"]==6
    assert v["cannot_match_empirical_s"]==9 and v["irreducible_vs_clairvoyant_s"]==12
    # Representative dimensions with a single nonzero term and no apparatus.
    m=fixture(np.arange(1,41,dtype=float)/10)
    m["A"][0]=[3.,-4.,0.]
    assert f.floor_wait(m,m["r"],np.eye(40)[0],[0.,.5])==17
    print("PASS one mode, equality, overflow, signed box vertices, hidden later violation, observability, gap accounting")
    print("Arithmetic CPU s after imports",round(process_time()-start,5))


if __name__=="__main__":
    if not __debug__:
        raise RuntimeError("do not disable assertions")
    def forbidden(*args,**kwargs):
        raise AssertionError("arithmetic fixtures only")
    np.load=np.random.default_rng=np.random.SeedSequence=forbidden
    check()
