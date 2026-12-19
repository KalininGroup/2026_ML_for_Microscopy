"""Offline design. Only geometry, slope class, uncertainty and two fixed witnesses enter."""
import numpy as np
from scipy.optimize import linprog
from scipy.special import i1
from fractions import Fraction as F
import json
from pathlib import Path
from time import perf_counter
from itertools import product
import sys
from settings import HEIGHTS,TV,EPS,KAPPA,BANDS,VERTICES,OUTSIDE,XS

def proposal(arm):
    # Real-valued LP solutions are proposals. The verifier needs no trust in the LP.
    secs=perf_counter()
    heights=np.asarray([float(t) for t in XS[arm]])
    n=heights.size
    r=np.linspace(.8,2.4,161)
    x=np.exp(-np.outer(r,heights))
    z=np.ones(len(r))
    A=np.vstack([np.column_stack([sign*x,-sign*x,-z]) for sign in [1,-1]])
    costs=np.r_[np.full(2*n,float(EPS)/float(KAPPA)),float(TV)]
    K=lambda d: (1+float(d)/1.2*np.expm1(-r*1.2)-np.exp(-r*float(d)))/(r*r)
    def M(a):
        v=float(a)*r
        return 2*i1(v)/v
    fits=[]
    for band, w in BANDS.items():
        contrasts=[K(w)-K(d) for d in OUTSIDE[band]]
        for amp,dz in VERTICES:
            factor=M(.4)/M(amp)*np.exp(r*float(dz))
            for delta in contrasts:
                target=delta*factor
                p=linprog(costs,A_ub=A,b_ub=np.r_[target,-target],bounds=(0,None),method="highs",
                    options={'primal_feasibility_tolerance':1.0e-9,'dual_feasibility_tolerance':1.0e-9})
                if not p.success:
                    raise ValueError(p.message)
                fits.append([round(1e12*(a-b)) for a,b in zip(p.x[:n],p.x[n:2*n])])
    return fits
if __name__=='__main__':
    out=Path(__file__).parent
    for arm in sys.argv[1:]or HEIGHTS:
        data=proposal(arm)
        print(arm,len(data),flush=True)
        with (out/('weights-'+arm+'.json')).open('x')as f:
            json.dump(data,f,separators=(',',':'))
