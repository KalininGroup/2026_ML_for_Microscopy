"""Optional lower-travel variant. The four paths in paths12 are unchanged."""
from functools import lru_cache

import numpy as np
from . import paths12

KINDS = paths12.KINDS + ("compact",)

# Start at column zero, visit each column once and have zero covariance
# with sample index. This is used only on an unpaired final line.
_CLOSING = (0,2,4,6,11,13,12,14,16,18,20,22,24,26,28,30,
            29,27,25,23,21,19,17,15,10,8,9,7,5,3,1)


@lru_cache(maxsize=16)
def _addresses(rows):
    addresses = []
    for j,r in enumerate(rows):
        cols = range(31) if j % 2 == 0 else range(30,-1,-1)
        if j == len(rows)-1 and len(rows) % 2:
            cols = _CLOSING
        addresses.extend(31*r+x for x in cols)
    return np.asarray(addresses,dtype=np.int64).tobytes()


def route(visit, ordinal, kind):
    """Same interface as paths12, with one additional in-scan path."""
    if kind != "compact":
        return paths12.route(visit,ordinal,kind)
    folded = paths12.route(visit,ordinal,"folded")
    if not ordinal:
        return folded
    rows = tuple(folded[::31]//31)
    return np.frombuffer(_addresses(rows),dtype=np.int64)


class View(paths12.View):
    """Keep the same row order and clock, exposing the compact flat array."""

    def __post_init__(self):
        route(self.base,self.ordinal,self.kind)

    @property
    def flat(self):
        return route(self.base,self.ordinal,self.kind)
