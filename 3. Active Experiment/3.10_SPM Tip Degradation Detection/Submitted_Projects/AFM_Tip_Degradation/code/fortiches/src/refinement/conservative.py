from .geometry import gated
import numpy as np

def limited(level,t,pitch):
    shift=gated(level,t,pitch)
    if shift is None:return None
    # Limit correction to moderate relief in the acquired region.
    z=level[t:]
    if np.quantile(z,.999)-np.median(z)>45:return None
    return shift
