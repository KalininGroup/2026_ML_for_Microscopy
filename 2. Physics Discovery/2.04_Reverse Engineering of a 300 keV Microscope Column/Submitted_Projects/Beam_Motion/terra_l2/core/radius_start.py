"""Initialize the camera-only fit across beam crossovers using pure single-lens radii."""
import numpy as np
from scipy.optimize import least_squares
from .inversion import physical,bounds,MU,SIG
from .incident import all_entrance
def radius_start(model,cols,verbose=False):
    t=model.a[cols].copy();b=bounds()[cols]
    t[[3,7]]=(model.hs[:,0]-MU[[3,7]])/SIG[[3,7]]
    X=model.X; usable=(X[:,18]==0.)
    def refine(ix,active,steps):
        subset=X[ix].copy();target=model.y[ix,2];se=np.maximum(model.se[ix,2],.0005+.004*target)
        def f(x):
            t[active]=x
            pred=all_entrance(physical(model.full(t)),subset,1)[:,3]
            return np.r_[(pred-target)/se,model.prior(t)]
        def j(x):
            return np.stack([(f(x+e)-f(x-e))/.002 for e in np.eye(len(active))*.001],1)
        result=least_squares(f,np.clip(t[active],-b[active]+1.e-6,b[active]-1.e-6),
            jac=j,bounds=(-b[active],b[active]),max_nfev=steps,x_scale='jac',xtol=5.e-6)
        t[active]=result.x
        if verbose:print('radius start',len(target),'frames',result.nfev,'steps',round(result.cost,2),np.round(t,3),flush=True)
    for i in range(3):
        ix=usable&(X[:,i]>0)&(np.count_nonzero(X[:,:3],axis=1)==1)
        if ix.sum()<2:continue
        sub=X[ix];target=model.y[ix,2];se=np.maximum(model.se[ix,2],.0007+.008*target)
        best=np.inf
        # In the thin-lens limit the inverse focal length scales with width × gain².
        # Sweep along its standardized gradient before fitting all variables independently.
        for k in np.linspace(-3.,3.,61):
            t[4*i+1:4*i+3]=np.clip(k*np.array([.83205,.55470]),-2.49,2.49)
            y=all_entrance(physical(model.full(t)),sub,1)[:,3]
            error=np.sum(((y-target)/se)**2)
            if error<best:
                best=error;winner=t[4*i+1:4*i+3].copy()
        t[4*i+1:4*i+3]=winner
        refine(ix,np.arange(4*i,4*i+4),15)
    refine(usable,np.r_[0:12,15],22)
    return t
