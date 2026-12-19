# Post-submission pilot, unpublished. Adapted from twinlitho.py (MIT, Kenan Elibol).
import numpy as np
from twinlitho import TwinLitho

def project(a, b):
    lo, hi = a.min()-4, a.max()
    for _ in range(24):
        mid = (lo+hi)/2
        if np.clip(a-mid,0,4).mean()>b:
            lo=mid
        else:
            hi=mid
    return np.clip(a-hi,0,4)

class Physics(TwinLitho):
    def inverse(self, target, steps=35, initial=None, penalty=.008,
                exposure=1.4, budget=None, snapshots=None):
        target_exposure=exposure*target
        cap=self.process.cap
        dose=np.clip(1.6*target if initial is None else initial,0,cap)
        rate=.95/self.process.gain**2
        trace=[]
        for i in range(1,steps+1):
            residual=self.forward(dose)-target_exposure
            trace.append(float(np.mean(.5*residual**2+penalty*dose)))
            raw=dose-rate*(self.adjoint(residual)+penalty)
            dose=np.clip(raw,0,cap) if budget is None else project(raw,budget)
            if snapshots is not None and i in (35,200):
                snapshots[i]=dose.copy()
        return dose,np.array(trace)
