"""Pseudo-Symmetry Detector: reindexing operators derived from the cell metric.

An integer matrix P acting on Miller indices (h -> P h) maps the reciprocal
lattice onto itself. If P^T G* P == G* exactly, P is a symmetry of the lattice
metric (its holohedry). If P^T G* P is only *close* to G*, the two indexings
h and P h predict almost the same spot positions: that is an indexing
ambiguity. Nothing here uses atomic positions or space-group information.

For aspirin (a = 11.429, c = 11.395 A) the detector returns, without being
told, T = [[0,0,1],[0,-1,0],[1,0,0]], i.e. (h,k,l) -> (l,-k,h).
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import numpy as np

from .config import Cell, Experiment


@dataclass
class PseudoOp:
    matrix: np.ndarray      # 3x3 integer, acts on column hkl
    distortion: float       # ||P^T G* P - G*|| / ||G*||
    max_shift_px: float     # largest radial spot shift between h and P h up to gmax

    def describe(self) -> str:
        names = "hkl"
        out = []
        for row in self.matrix:
            terms = []
            for coef, n in zip(row, names):
                if coef == 0:
                    continue
                sign = "-" if coef < 0 else "+"
                mag = "" if abs(coef) == 1 else str(abs(coef))
                terms.append(f"{sign}{mag}{n}")
            s = "".join(terms).lstrip("+")
            out.append(s or "0")
        return "(h,k,l) -> (" + ",".join(out) + ")"


def _candidates() -> np.ndarray:
    mats = np.array(list(itertools.product((-1, 0, 1), repeat=9)), dtype=int).reshape(-1, 3, 3)
    det = np.rint(np.linalg.det(mats)).astype(int)
    return mats[np.abs(det) == 1]


_CANDIDATES = None


def _distortions(cell: Cell) -> tuple[np.ndarray, np.ndarray]:
    global _CANDIDATES
    if _CANDIDATES is None:
        _CANDIDATES = _candidates()
    Gs = cell.reciprocal_metric
    P = _CANDIDATES
    D = np.einsum("nji,jk,nkl->nil", P, Gs, P) - Gs
    return P, np.linalg.norm(D, axis=(1, 2)) / np.linalg.norm(Gs)


def metric_symmetry(cell: Cell, tol: float = 1e-6) -> list[np.ndarray]:
    """Exact symmetry operations of the lattice metric (the holohedry), incl. -I."""
    P, d = _distortions(cell)
    return [m for m in P[d < tol]]


def friedel_group() -> list[np.ndarray]:
    I = np.eye(3, dtype=int)
    return [I, -I]


def _coset_key(P: np.ndarray, group: list[np.ndarray]) -> tuple:
    return max(tuple((S @ P).ravel()) for S in group)


def detect(cell: Cell, tol: float = 0.02, exact_tol: float = 1e-6,
           gmax: float = 1.0, exp: Experiment = Experiment()) -> list[PseudoOp]:
    """Pseudo-symmetry operators, one per coset of the exact metric symmetry group,
    sorted by distortion (most dangerous first)."""
    P, d = _distortions(cell)
    group = [m for m in P[d < exact_tol]]
    seen, out = set(), []
    order = np.argsort(d)
    H, Gv = cell.hkl_table(gmax)
    g0 = np.linalg.norm(Gv, axis=1)
    B = cell.reciprocal
    for i in order:
        if d[i] < exact_tol or d[i] > tol:
            continue
        key = _coset_key(P[i], group)
        if key in seen:
            continue
        seen.add(key)
        coset = [S @ P[i] for S in group]
        proper = [m for m in coset if round(np.linalg.det(m)) == 1] or coset
        rep = np.array(max(tuple(m.ravel()) for m in proper), dtype=int).reshape(3, 3)
        g1 = np.linalg.norm((H @ rep.T) @ B.T, axis=1)
        shift = float(np.abs(g1 - g0).max() / exp.calibration)
        out.append(PseudoOp(rep, float(d[i]), shift))
    return out


# ---------------------------------------------------------------- canonical keys
_OFF = 64          # |h|, |k|, |l| < 64


def encode(H: np.ndarray) -> np.ndarray:
    H = np.asarray(H, dtype=np.int64)
    if H.size and np.abs(H).max() >= _OFF:
        raise ValueError(f"|h|, |k|, |l| must be below {_OFF}; reduce the resolution limit or cell size")
    H = H + _OFF
    return (H[..., 0] * 128 + H[..., 1]) * 128 + H[..., 2]


def decode(code: np.ndarray) -> np.ndarray:
    code = np.asarray(code, dtype=np.int64)
    l = code % 128
    k = (code // 128) % 128
    h = code // (128 * 128)
    return np.stack([h, k, l], axis=-1) - _OFF


def canonical(H: np.ndarray, group: list[np.ndarray]) -> np.ndarray:
    """Code of the symmetry-equivalent representative (max code) of each hkl."""
    H = np.atleast_2d(np.asarray(H, dtype=np.int64))
    codes = np.stack([encode(H @ np.asarray(S).T) for S in group])
    return codes.max(axis=0)


def is_representative(H: np.ndarray, group: list[np.ndarray]) -> np.ndarray:
    return canonical(H, group) == encode(H)
