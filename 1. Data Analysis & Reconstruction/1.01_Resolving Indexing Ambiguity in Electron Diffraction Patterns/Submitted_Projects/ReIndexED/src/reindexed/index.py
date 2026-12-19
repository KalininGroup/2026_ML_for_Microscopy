"""Geometric Indexing: crystal orientation and hkl per spot from the cell metric alone.

1. Candidate orientations from pairs of strong spots: |q| and the angle between
   two spots are matched against the reciprocal lattice (TRIAD rotation).
   The first spot of each pair only takes one hkl per symmetry orbit of the
   lattice metric, which removes equivalent solutions.
2. All candidates are scored at once by rounding the observed q to fractional
   hkl (vectorised), the best ones are scored exactly against predicted spots.
3. Least-squares refinement of orientation, beam centre and scale, with a
   penalty that keeps every indexed spot inside the precession band
   (tol = |g| tan(phi) + slack).
4. The alternative indexing P h (P from the pseudo-symmetry detector) is
   refined from the same spots to measure how much geometry can tell them apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from .config import Cell, Experiment
from .pseudosym import is_representative


@dataclass
class Indexing:
    frame: str
    ok: bool
    R: np.ndarray = field(default_factory=lambda: np.eye(3))
    center: np.ndarray = field(default_factory=lambda: np.zeros(2))
    scale: float = 1.0
    hkl: np.ndarray = field(default_factory=lambda: np.zeros((0, 3), int))   # per spot
    indexed: np.ndarray = field(default_factory=lambda: np.zeros(0, bool))
    n_spots: int = 0
    n_indexed: int = 0
    rms_px: float = np.nan
    rms_alt_px: float = np.nan
    chi2: float = np.nan
    chi2_alt: float = np.nan
    chance: float = np.nan           # fraction of spots a random orientation indexes
    chance_corrected: float = np.nan # (hit - chance) / (1 - chance)
    zone_axis: tuple = (0, 0, 0)
    zone_angle_deg: float = np.nan
    message: str = ""
    xy: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))   # observed spots, px

    def summary(self) -> dict:
        return {
            "frame": self.frame, "indexed_ok": self.ok, "n_spots": self.n_spots,
            "n_indexed": self.n_indexed, "rms_px": self.rms_px, "rms_alt_px": self.rms_alt_px,
            "chi2": self.chi2, "chi2_alt": self.chi2_alt, "scale": self.scale,
            "center_x": float(self.center[0]), "center_y": float(self.center[1]),
            "chance": self.chance, "chance_corrected": self.chance_corrected,
            "zone_axis": "[" + " ".join(str(int(v)) for v in self.zone_axis) + "]",
            "zone_angle_deg": self.zone_angle_deg, "message": self.message,
        }


# ---------------------------------------------------------------- geometry
def to_q(xy, center, exp: Experiment, scale: float = 1.0) -> np.ndarray:
    """Detector pixels to reciprocal-space vectors on the Ewald sphere (lab frame)."""
    p = (np.asarray(xy, float) - np.asarray(center, float)) * exp.calibration * scale
    qz = -(p ** 2).sum(1) / (2 * exp.k)
    return np.column_stack([p, qz])


def excitation(g: np.ndarray, exp: Experiment) -> tuple[np.ndarray, np.ndarray]:
    """Excitation error s (distance to the Ewald sphere along z) and the precession tolerance."""
    s = g[..., 2] + (g[..., 0] ** 2 + g[..., 1] ** 2) / (2 * exp.k)
    tol = np.linalg.norm(g, axis=-1) * np.tan(exp.precession) + exp.excitation_slack
    return s, tol


def predict(R: np.ndarray, Gc: np.ndarray, exp: Experiment) -> tuple[np.ndarray, np.ndarray]:
    g = Gc @ R.T
    s, tol = excitation(g, exp)
    return g, np.abs(s) < tol


def match(R, q, Gc, exp: Experiment, tol_px: float = 3.0):
    """Nearest excited prediction for each observed spot: (ok mask, table index, distance px)."""
    g, exc = predict(R, Gc, exp)
    idx_exc = np.flatnonzero(exc)
    if idx_exc.size == 0:
        return np.zeros(len(q), bool), np.zeros(len(q), int), np.full(len(q), np.inf)
    d, j = cKDTree(g[idx_exc, :2]).query(q[:, :2])
    d = d / exp.calibration
    return d < tol_px, idx_exc[j], d


def _triad(u: np.ndarray, v: np.ndarray) -> np.ndarray:
    """Orthonormal frames (..., 3, 3) whose first axis is u and whose third is u x v."""
    e1 = u / np.linalg.norm(u, axis=-1, keepdims=True)
    e3 = np.cross(u, v)
    e3 /= np.linalg.norm(e3, axis=-1, keepdims=True)
    e2 = np.cross(e3, e1)
    return np.stack([e1, e2, e3], axis=-1)


# ---------------------------------------------------------------- candidate search
def candidate_orientations(q, inten, cell: Cell, exp: Experiment, group,
                           nstrong: int = 14, rtol: float = 0.03, atol_deg: float = 2.5,
                           gmax: float | None = None) -> np.ndarray:
    qn = np.linalg.norm(q, axis=1)
    gmax = gmax or float(qn.max() * 1.05 + 0.02)
    H, Gc = cell.hkl_table(gmax)
    GN = np.linalg.norm(Gc, axis=1)
    rep = is_representative(H, group)
    order = np.argsort(-inten)
    sel = [i for i in order if qn[i] > 0.12][:nstrong]
    cand = {i: np.flatnonzero(np.abs(GN - qn[i]) < rtol * qn[i] + 0.006) for i in sel}
    atol = np.radians(atol_deg)
    Rs = []
    for ii, i in enumerate(sel):
        ci = cand[i][rep[cand[i]]]
        for j in sel[ii + 1:]:
            cj = cand[j]
            if ci.size == 0 or cj.size == 0:
                continue
            ang = np.arccos(np.clip(q[i] @ q[j] / qn[i] / qn[j], -1, 1))
            if not np.radians(15) < ang < np.radians(165):
                continue
            Gi, Gj = Gc[ci], Gc[cj]
            cosm = (Gi @ Gj.T) / np.outer(GN[ci], GN[cj])
            a, b = np.nonzero(np.abs(np.arccos(np.clip(cosm, -1, 1)) - ang) < atol)
            if a.size == 0:
                continue
            Tl = _triad(q[i], q[j])                     # lab frame
            Tc = _triad(Gi[a], Gj[b])                   # crystal frame, (m, 3, 3)
            Rs.append(np.einsum("ij,mkj->mik", Tl, Tc))  # R = Tl Tc^T
    return np.concatenate(Rs) if Rs else np.zeros((0, 3, 3))


def fast_scores(Rs: np.ndarray, q: np.ndarray, cell: Cell, exp: Experiment,
                tol_px: float = 3.0, chunk: int = 4096) -> np.ndarray:
    """Number of spots that land on an excited reciprocal lattice point, for each R."""
    A, B = cell.direct, cell.reciprocal
    out = np.empty(len(Rs), int)
    for s in range(0, len(Rs), chunk):
        R = Rs[s:s + chunk]
        hf = np.einsum("ni,mij,jk->mnk", q, R, A)           # fractional hkl (A^T R^T q)
        hi = np.rint(hf)
        g = np.einsum("mij,jk,mnk->mni", R, B, hi)          # predicted lab vectors
        sx, tol = excitation(g, exp)
        dxy = np.linalg.norm(g[..., :2] - q[None, :, :2], axis=-1) / exp.calibration
        ok = (dxy < tol_px) & (np.abs(sx) < tol) & (np.abs(hi).sum(-1) > 0)
        out[s:s + chunk] = ok.sum(1)
    return out


# ---------------------------------------------------------------- refinement
def _residuals(p, R0, Hs, xy, center, cell: Cell, exp: Experiment):
    R = Rotation.from_rotvec(p[:3]).as_matrix() @ R0
    q = to_q(xy, center + p[3:5], exp, p[5])
    g = Hs @ cell.reciprocal.T @ R.T
    pos = (q[:, :2] - g[:, :2]).ravel() / exp.calibration
    s, tol = excitation(g, exp)
    return pos, 10 * np.clip(np.abs(s) / tol - 1, 0, None)


def refine(R0, Hs, xy, center, cell: Cell, exp: Experiment, scale0: float = 1.0,
           fix_center: bool = False):
    """Refine orientation, beam centre and detector scale. Returns R, centre, scale, rms, chi2."""
    p0 = np.r_[0, 0, 0, 0, 0, scale0]
    if fix_center:
        f = lambda p: np.concatenate(_residuals(np.r_[p[:3], 0, 0, p[3]], R0, Hs, xy, center, cell, exp))
        r = least_squares(f, np.r_[0, 0, 0, scale0])
        p = np.r_[r.x[:3], 0, 0, r.x[3]]
    else:
        f = lambda p: np.concatenate(_residuals(p, R0, Hs, xy, center, cell, exp))
        p = least_squares(f, p0).x
    pos, _ = _residuals(p, R0, Hs, xy, center, cell, exp)
    R = Rotation.from_rotvec(p[:3]).as_matrix() @ R0
    rms = float(np.sqrt(np.mean(pos ** 2))) if pos.size else np.nan
    return R, np.asarray(center, float) + p[3:5], float(p[5]), rms, float((pos ** 2).sum())


def kabsch(Hs_from: np.ndarray, g_target: np.ndarray, cell: Cell) -> np.ndarray:
    """Rotation that takes B @ Hs_from closest to g_target (lab)."""
    P = Hs_from @ cell.reciprocal.T
    U, _, Vt = np.linalg.svd(P.T @ g_target)
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    return (U @ D @ Vt).T


def zone_axis(R: np.ndarray, cell: Cell, nmax: int = 2):
    """Nearest low-index zone axis [uvw] to the beam and its angle in degrees."""
    beam = R.T @ np.array([0, 0, 1.0])
    rng = np.arange(-nmax, nmax + 1)
    U = np.array(np.meshgrid(rng, rng, rng, indexing="ij")).reshape(3, -1).T
    U = U[(np.abs(U).sum(1) > 0) & (np.gcd.reduce(np.abs(U), axis=1) == 1)]
    D = U @ cell.direct.T
    cos = np.abs(D @ beam) / np.linalg.norm(D, axis=1)
    i = int(cos.argmax())
    u = U[i] * (1 if (U[i] @ cell.direct.T) @ beam >= 0 else -1)
    return tuple(int(v) for v in u), float(np.degrees(np.arccos(min(cos[i], 1.0))))


def chance_rate(q, cell: Cell, exp: Experiment, n: int = 32, tol_px: float = 3.0,
                seed: int = 0) -> float:
    Rs = Rotation.random(n, random_state=seed).as_matrix()
    return float(fast_scores(Rs, q, cell, exp, tol_px).mean() / max(len(q), 1))


# ---------------------------------------------------------------- driver
def index_frame(frame: str, xy, inten, center, cell: Cell, exp: Experiment, group,
                alt_op: np.ndarray | None = None, scale0: float = 1.0,
                nstrong: int = 14, rtol: float = 0.03, atol_deg: float = 2.5,
                tol_px: float = 3.0, top: int = 24, min_indexed: int = 6) -> Indexing:
    xy = np.asarray(xy, float)
    n = len(xy)
    res = Indexing(frame, False, center=np.asarray(center, float), n_spots=n, xy=xy)
    if n < min_indexed:
        res.message = "too few spots"
        return res
    q = to_q(xy, center, exp, scale0)
    gmax = float(np.linalg.norm(q, axis=1).max() * 1.05 + 0.02)
    H, Gc = cell.hkl_table(gmax)
    Rs = candidate_orientations(q, inten, cell, exp, group, nstrong, rtol, atol_deg, gmax)
    if len(Rs) == 0:
        res.message = "no candidate orientation"
        return res
    fs = fast_scores(Rs, q, cell, exp, tol_px)
    best = None
    for k in np.argsort(-fs)[:top]:
        ok, idx, _ = match(Rs[k], q, Gc, exp, tol_px)
        if best is None or ok.sum() > best[0]:
            best = (int(ok.sum()), Rs[k], ok, idx)
    if best is None or best[0] < min_indexed:
        res.message = f"best candidate indexes only {0 if best is None else best[0]} spots"
        return res

    # two refinement passes: refine, re-match with the new centre/scale, refine again
    _, R, ok, idx = best
    c, sc = np.asarray(center, float), scale0
    for _ in range(2):
        R, c, sc, rms, chi2 = refine(R, H[idx[ok]], xy[ok], c, cell, exp, sc)
        q = to_q(xy, c, exp, sc)
        ok, idx, _ = match(R, q, Gc, exp, tol_px)
    R, c2, sc, rms, chi2 = refine(R, H[idx[ok]], xy[ok], c, cell, exp, sc, fix_center=True)
    hkl = np.zeros((n, 3), int)
    hkl[ok] = H[idx[ok]]
    res.ok, res.R, res.center, res.scale = True, R, c2, sc
    res.hkl, res.indexed, res.n_indexed = hkl, ok, int(ok.sum())
    res.rms_px, res.chi2 = rms, chi2

    # alternative indexing P h from the same spots
    if alt_op is not None:
        Ht = hkl[ok] @ np.asarray(alt_op).T
        g_obs = hkl[ok] @ cell.reciprocal.T @ R.T
        R_alt = kabsch(Ht, g_obs, cell)
        _, _, _, rms_alt, chi2_alt = refine(R_alt, Ht, xy[ok], c2, cell, exp, sc, fix_center=True)
        res.rms_alt_px, res.chi2_alt = rms_alt, chi2_alt

    res.chance = chance_rate(q, cell, exp, tol_px=tol_px)
    hit = res.n_indexed / n
    res.chance_corrected = float((hit - res.chance) / (1 - res.chance)) if res.chance < 1 else np.nan
    res.zone_axis, res.zone_angle_deg = zone_axis(R, cell)
    res.message = "ok"
    return res
