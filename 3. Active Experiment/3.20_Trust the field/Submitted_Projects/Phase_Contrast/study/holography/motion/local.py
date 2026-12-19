"""Routed physical registration or localized change estimator."""
import numpy as np
from . import localized,registration,scoring

def _fit(readouts,features,info):
    """Internal batch function, with the same float32 observation convention as training."""
    n=len(info)
    if n==0 or readouts.shape!=(n,5,128,128) or features.shape!=(n,12,32,32):
        raise ValueError("Unexpected shape after phase extraction.")
    if not np.isfinite(readouts).all() or not np.isfinite(features).all() or not np.isfinite(info).all():
        raise ValueError("Invalid temporal evidence.")
    if np.any(info<=1.e-10):
        raise ValueError("No usable joint sideband information.")
    # Keep a nonsingleton mode-reduction order, as in the original registration implementation.
    a,b=readouts[:,1:],features[:,8:12]
    if n==1:
        a=np.repeat(a,2,axis=0)
        b=np.repeat(b,2,axis=0)
    reg={k:v[:n] for k,v in registration.register(a,b).items()}
    loc=localized.details(dict(readouts=readouts,features=features))
    if not all(np.isfinite(v).all() for group in (reg,loc) for v in group.values()):
        raise ValueError("Invalid correction diagnostics.")
    route=(reg["improvement"]>=12.) & (reg["explained"]>=.30)
    phase=np.where(route[:,None,None],reg["avg"],loc["phase"])
    x=scoring.predictors(features,info,readouts,phase,reg,loc)
    return phase,x,reg,loc,route
