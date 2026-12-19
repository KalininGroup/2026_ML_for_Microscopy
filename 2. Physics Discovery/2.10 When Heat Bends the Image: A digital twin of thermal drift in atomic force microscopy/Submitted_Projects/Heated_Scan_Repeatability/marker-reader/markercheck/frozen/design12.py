"""Numerical excerpts from Study 12B design12.py. See sources.json."""

import numpy as np
from functools import lru_cache
from . import compact12

PITCH_NM=22.4

@lru_cache(None)
def route(v,j,kind):
 if j==0:return compact12.route(v,j,'forward')
 if kind=='triangle':
    seq=list(v.rows)[::2]+list(v.rows)[1::2][::-1]
    return np.array([r*31+c for i,r in enumerate(seq) for c in (range(31) if i%2==0 else reversed(range(31)))])
 if kind=='serpentine':
    return np.array([r*31+c for i,r in enumerate(v.rows)for c in (range(31)if i%2==0 else reversed(range(31)))])
 return compact12.route(v,j,kind)
