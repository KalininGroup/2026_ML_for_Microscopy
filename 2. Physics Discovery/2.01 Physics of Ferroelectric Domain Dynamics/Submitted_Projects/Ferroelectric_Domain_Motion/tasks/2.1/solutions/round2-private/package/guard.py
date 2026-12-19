"""One acquisition ahead. Only a copied prefix is available."""
import numpy as np
from movie import mask, threshold
from models import forecast as frozen

def forecast(prefix,method):
    if method in ("copy","bounded"):
        return frozen(prefix,method)
    if method not in ("quiet","guard"):
        raise ValueError(method)
    if prefix.ndim!=3 or len(prefix)<3 or not np.isfinite(prefix).all():
        raise ValueError("invalid prefix")
    t=threshold(prefix)
    prev,last=[mask(frame,t) for frame in prefix[-2:]]
    if np.mean(prev!=last) <= .03:
        return t,last
    _,proposed=frozen(prefix,"bounded")
    if method=="quiet":
        return t,proposed
    from update import refine
    return t,refine(prefix,t,prev,last,proposed)
