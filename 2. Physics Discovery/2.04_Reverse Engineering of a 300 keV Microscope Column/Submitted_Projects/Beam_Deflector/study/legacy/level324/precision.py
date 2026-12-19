"""Stable staged camera-current inverse from public aperture and count data."""
from sourcefit import *
from time import monotonic

class Probe(Inputs):
    def __init__(self,frames):
        super().__init__(frames)
        self.logdelta=1e-5
        self.prior_center=np.zeros(13)
    def step(self,q=None,steps=40,central=True):
        q0=np.zeros(13) if q is None else q.copy()
        mi=np.full(13,-2.5);ma=np.full(13,2.5)
        mi[[3,7,11]]=0.;ma[[3,7,11]]=4.
        q0=np.maximum(mi+1e-8,np.minimum(ma-1e-8,q0))
        active=self.active
        def f(p):
            v=q0.copy();v[active]=p
            return self.residual(v)
        def jac(p):
            if not central:
                ref=f(p);return np.column_stack([(f(p+d)-ref)/self.logdelta for d in np.eye(len(p))*self.logdelta])
            return np.column_stack([(f(p+d)-f(p-d))/(2*self.logdelta) for d in np.eye(len(p))*self.logdelta])
        r=least_squares(f,q0[active],jac=jac,bounds=(mi[active],ma[active]),max_nfev=steps,ftol=1e-8)
        q0[active]=r.x
        cov=np.eye(13)
        U,S,V=np.linalg.svd(r.jac,full_matrices=False)
        cov[np.ix_(active,active)]=(V.T/S**2)@V
        return q0,cov,r.cost*2,r.nfev

def execute(frames,tol=1e-7,progress=None):
    p=Probe(frames)
    q=None
    for sig,h,step,central in [(.001,.4,.0001,False),(.00003,.4,.0001,True),(1e-6,.25,.00005,True),
                                  (1e-7,.2,.00005,True),(1e-8,.125,.0001,True)]:
        p.isig=sig;p.h=h;p.logdelta=step
        q,cov,cost,n=p.step(q,60,central)
        if progress:progress(p,q,cov,cost,n)
        if sig<=tol:break
    return q,cov,cost

