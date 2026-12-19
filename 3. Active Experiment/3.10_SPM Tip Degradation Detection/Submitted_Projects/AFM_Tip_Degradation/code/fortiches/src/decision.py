from pathlib import Path
import numpy as np
from functools import lru_cache
@lru_cache
def trees():
    with np.load(Path(__file__).with_name('satellite.npz')) as w:
        return dict(w)

def probability(a):
    w=trees()
    if a.shape!=(int(w["dimension"]),) or not np.isfinite(a).all():raise ValueError("Invalid geometry")
    node=w['roots']
    while True:
        live=w['left'][node]>=0
        if not live.any():return float(w['prob'][node].mean())
        idx=node[live]
        node=node.copy()
        node[live]=np.where(a[w['feature'][idx]]<=w['threshold'][idx],w['left'][idx],w['right'][idx])

