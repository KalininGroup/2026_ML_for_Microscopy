"""Study 06 marker acquisition permutations. Only the paid Visit and route are used.

Each flat entry is GLOBAL: row = address // 31 and column = address % 31.
The nth address pairs with the nth visit.pixels time. Arrays cannot be mutated.
Temporal perturbations and visit ordinals belong to the base visit even on swap.
"""
from dataclasses import dataclass
from functools import lru_cache
import numpy as np

SIDE = 31
BASE_ROUTES = ('forward', 'snake', 'two', 'fixed')
ROUTES = BASE_ROUTES + tuple('swap_' + key for key in BASE_ROUTES)

# Exact finite optima from Study 05 marker-order/designs.csv, with alternating
# columns and |jump|<=2 in the local row list. 'fixed' fixes first and last ROW.
PERMUTATIONS = {
    'two': {7: (0,2,4,6,5,3,1), 8: (0,2,4,6,7,5,3,1)},
    'fixed': {7: (0,2,1,3,5,4,6), 8: (0,1,3,2,4,6,5,7)},
}

def _key(v, route):
    if isinstance(v, View):
        if route is not None and v.route != route:
            raise ValueError("View and requested route disagree")
        route, v = v.route, v.base
    if route is None:
        route = 'forward'
    if route not in ROUTES:
        raise ValueError(f"Unknown acquisition route {route!r}")
    q, k = v.q, v.k
    if q not in (1, 2, 3, 4) or k not in range(q):
        raise ValueError("Bad patch count or visit ordinal")
    if v.start < 96:
        if (q, k) != (1, 0):
            raise ValueError("The pre-scan reference must be a full sweep")
        route = 'forward'
    if route.startswith('swap_') and q != 4:
        raise ValueError("The equal-size visit swap requires four returns")
    if route.endswith(('two', 'fixed')) and q != 4:
        raise ValueError("The seven/eight-row certificate requires four returns")
    return q, k, route

@lru_cache(maxsize=128)
def _indices(q, k, route):
    mask = (0,2,1,3)[k] if route.startswith('swap_') else k
    mode = route.removeprefix('swap_')
    spatial = tuple(range(mask, SIDE, q))
    m = len(spatial)
    if m != len(range(k, SIDE, q)):
        raise ValueError("Visit swap changed the sample count")
    permutation = PERMUTATIONS[mode][m] if mode in PERMUTATIONS else tuple(range(m))
    sequence = tuple(spatial[i] for i in permutation)
    ascending = tuple(range(SIDE))
    descending = ascending[::-1]
    values = [SIDE*r + col for j,r in enumerate(sequence)
              for col in (descending if mode != 'forward' and j%2 else ascending)]
    # A bytes backing store prevents an in-place mutation from affecting any future call.
    flat = np.frombuffer(np.asarray(values, dtype=np.int64).tobytes(), dtype=np.int64)
    return spatial, sequence, flat

def rows(v, route=None):
    """Sorted original row indices in the physical patch, after a possible mask swap."""
    return _indices(*_key(v, route))[0]

def chronological_rows(v, route=None):
    """Global marker rows, in chronological order."""
    return _indices(*_key(v, route))[1]

def order(v, route=None):
    """Read-only int64 vector of 31² global addresses in actual sampling order."""
    return _indices(*_key(v, route))[2]

@dataclass(frozen=True)
class View:
    """Preserve the paid clock exactly. In particular .k never becomes the spatial residue."""
    base: object
    route: str = 'forward'

    def __post_init__(self):
        if isinstance(self.base, View):
            raise ValueError("Pass an unwrapped paid Visit")
        if order(self).size != self.base.samples:
            raise ValueError("Address count differs from paid timing")

    @property
    def rows(self): return rows(self)
    @property
    def chronological_rows(self): return chronological_rows(self)
    @property
    def flat(self): return order(self)
    @property
    def mask_index(self): return self.rows[0]
    @property
    def start(self): return self.base.start
    @property
    def q(self): return self.base.q
    @property
    def k(self): return self.base.k
    @property
    def extra(self): return self.base.extra
    @property
    def center(self): return self.base.center
    @property
    def end(self): return self.base.end
    @property
    def samples(self): return self.base.samples
    @property
    def pixels(self): return self.base.pixels
    @property
    def duration(self): return self.base.duration
    @property
    def release(self): return self.base.release
