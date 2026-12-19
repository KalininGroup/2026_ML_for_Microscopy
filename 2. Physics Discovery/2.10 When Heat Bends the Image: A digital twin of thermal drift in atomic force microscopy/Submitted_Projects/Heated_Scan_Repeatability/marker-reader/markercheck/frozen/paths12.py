"""Fixed marker paths. Element i is the global address acquired at visit.pixels[i].

Pass an unmodified schedule.Visit. Ordinal 0 is warm, and 1..q are the
in-scan returns. Neither the slot times nor the paid spatial mask changes.
"""
from dataclasses import dataclass
from functools import lru_cache
from operator import index

import numpy as np


KINDS = ("forward", "alternating", "balanced", "folded")

# Local indices from the prior onset_clock.py design. Each ordering has
# zero centered time-coordinate product except the ten-row one (abs 1/2).
_ORDER = {
    31: (3,2,4,6,8,10,12,14,16,21,20,22,24,26,28,30,29,27,25,23,18,19,17,15,13,11,9,7,5,0,1),
    16: (0,5,4,6,8,10,11,14,15,13,12,9,7,2,3,1),
    15: (0,5,4,6,8,9,12,14,13,11,10,7,2,3,1),
    11: (0,2,5,9,8,10,6,7,4,3,1),
    10: (1,2,4,7,8,9,6,5,3,0),
    8: (2,1,4,6,7,5,3,0),
    7: (1,2,4,6,5,3,0),
}


@lru_cache(maxsize=64)
def _addresses(rows, ordinal, kind):
    if kind == "folded":
        cols = _ORDER[31]
        ids = [31 * rows[r] + x for j, r in enumerate(_ORDER[len(rows)])
               for x in (cols[::-1] if j % 2 else cols)]
    else:
        ids = [31 * r + x for r in rows for x in range(31)]
        # Reverse the complete address list. Keep timestamps chronological.
        if ((kind == "alternating" and ordinal % 2 == 0)
                or (kind == "balanced" and ordinal in (2, 3))):
            ids.reverse()
    return np.asarray(ids, dtype=np.int64).tobytes()


def route(visit, ordinal, kind):
    """Read-only 1-D int64 addresses. All warm paths retain the forward sweep."""
    if kind not in KINDS:
        raise ValueError(f"Unknown marker path {kind!r}")
    if hasattr(visit, "flat"):
        raise ValueError("Pass the original Visit, without an existing path")
    q, k, j = index(visit.q), index(visit.k), index(ordinal)
    if q not in (1, 2, 3, 4) or not 0 <= k < q:
        raise ValueError("Expected a supported interlace")
    rows = tuple(visit.rows)
    if rows != tuple(range(k, 31, q)) or visit.samples != 31 * len(rows):
        raise ValueError("Inconsistent visit mask or sample count")
    if visit.start < 96:
        if (q, k, j) != (1, 0, 0):
            raise ValueError("The warm visit must be a full sweep with ordinal 0")
        kind = "forward"
    elif j != k + 1:
        raise ValueError("In-scan ordinal must equal visit.k + 1")
    # Cache bytes rather than a shared ndarray whose shape could be reassigned.
    return np.frombuffer(_addresses(rows, j, kind), dtype=np.int64)


@dataclass(frozen=True)
class View:
    """Expose the original Visit and its chronological .flat to readout6."""
    base: object
    ordinal: int
    kind: str

    def __post_init__(self):
        route(self.base, self.ordinal, self.kind)

    @property
    def flat(self):
        return route(self.base, self.ordinal, self.kind)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "base"), name)
