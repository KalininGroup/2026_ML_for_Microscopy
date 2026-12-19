"""Instrument and lattice geometry. Only the organizer cell metric and instrument
metadata enter here. No atomic positions, no space group."""
import numpy as np

CELL = (11.429, 6.597, 11.395, 90.0, 95.750, 90.0)   # organizer brief
CAL = 0.00583            # A^-1 per pixel, datainfo.txt
PRECESSION = np.deg2rad(1.0)   # semi-angle, datainfo.txt
KV = 200.0               # JEOL JEM-F200 accelerating voltage


def wavelength(kv=KV):
    """Relativistic electron wavelength in A."""
    h = 6.62607015e-34; m = 9.1093837015e-31; e = 1.602176634e-19; c = 299792458.0
    V = kv * 1e3
    return h / np.sqrt(2 * m * e * V * (1 + e * V / (2 * m * c * c))) * 1e10


LAMBDA = wavelength()


def direct_matrix(cell=CELL):
    """Rows are a, b, c in a Cartesian frame (A)."""
    a, b, c, al, be, ga = cell
    al, be, ga = np.deg2rad([al, be, ga])
    ax = np.array([a, 0, 0.0])
    bx = np.array([b * np.cos(ga), b * np.sin(ga), 0.0])
    cx = c * np.cos(be)
    cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
    cz = np.sqrt(max(c * c - cx * cx - cy * cy, 0.0))
    return np.array([ax, bx, [cx, cy, cz]])


def recip_matrix(cell=CELL):
    """Rows are a*, b*, c* (A^-1), crystallographic convention (no 2 pi)."""
    return np.linalg.inv(direct_matrix(cell)).T


def lattice_points(gmax, cell=CELL):
    """All integer hkl (except 000) with |g| <= gmax. Returns hkl (N,3) int, g (N,3)."""
    B = recip_matrix(cell)
    A = direct_matrix(cell)
    lim = np.ceil(gmax * np.linalg.norm(A, axis=1)).astype(int)
    r = [np.arange(-n, n + 1) for n in lim]
    hkl = np.stack(np.meshgrid(*r, indexing='ij'), -1).reshape(-1, 3)
    g = hkl @ B
    n = np.linalg.norm(g, axis=1)
    ok = (n <= gmax) & (n > 0)
    return hkl[ok], g[ok]


# Proper rotations of the metric pseudo-lattice (a ~ c): index transformations
# h' = h @ OPS[i].  Identity, 2 along b, and the two a<->c exchanges.
OPS = np.array([
    [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    [[-1, 0, 0], [0, 1, 0], [0, 0, -1]],
    [[0, 0, 1], [0, -1, 0], [1, 0, 0]],
    [[0, 0, -1], [0, -1, 0], [-1, 0, 0]],
])
OP_NAMES = ['h,k,l', '-h,k,-l', 'l,-k,h', '-l,-k,-h']
