"""Which lattice planes made these bands? Geometry of a CIF structure, all plausible answers returned.

1. A band is the trace of a lattice plane that contains the source point. Two points on its centre line give two directions,
   their cross product is the plane normal N in LAB. This holds for any projection law.
2. Angles between normals do not depend on orientation, camera rotation or on which band is which. Pairs of bands are
   matched to pairs of (hkl) with the same angle; each match gives one trial orientation.
3. Every trial is scored on ALL bands: how well they are explained, whether the strong predicted bands were seen, and,
   weakly, the band widths W = 2 asin(lambda / 2d). Trials that differ by a rotation of the Laue class are the same answer.
4. Answers within `margin` of the best are all returned. One answer is called unique only if nothing else is close.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from kikuchialign.digital_twin.crystal_model import Crystal, band_half_width
from kikuchialign.mechanics.coordinate_frames import angle_between, unit
from kikuchialign.optics.detector_projection import Camera

from .band_detection import Band

INV_D_MAX, MIN_F = 9.0, 0.08      # planes tried: d above 0.11 nm, |F| above 8 % of the strongest
MAX_PLANES, MAX_START = 120, 60   # large cells: score with the strongest planes only, start from pairs of the very strongest. All planes would take minutes


@dataclass
class Solution:
    R: np.ndarray                      # crystal Cartesian -> LAB at the present stage setting
    score: float                       # 0 to 1
    residual_deg: float                # rms angle between measured and predicted normals of the matched bands
    hkl: list = field(default_factory=list)      # per band, None if unexplained
    missing: list = field(default_factory=list)  # strong predicted bands inside the field that were not found


def band_normal(b: Band, cam: Camera) -> np.ndarray:
    c, s = np.cos(b.theta), np.sin(b.theta)
    h = max(30.0, b.length / 3)
    pts = [np.array([b.rho * c - t * s, b.rho * s + t * c]) for t in (b.along - h, b.along + h)]
    n = [cam.vector((p[0], -p[1])) for p in pts]
    return unit(np.cross(n[0], n[1]))


def _triad(a, b):
    """Orthonormal frames from pairs of vectors, shape (..., 3, 3), rows = frame axes."""
    x = unit(a)
    z = unit(np.cross(a, b))
    return np.stack([x, np.cross(z, x), z], -2)


def same_orientation(R1, R2, rotations, tol_rad) -> bool:
    for S in rotations:
        D = R1 @ S @ R2.T
        if np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1)) < tol_rad:
            return True
    return False


def index_bands(bands: list[Band], crystal: Crystal, cam: Camera, half_field_px: float = 256, tol_deg: float = 1.2, min_F: float = MIN_F,
                inv_d_max: float = INV_D_MAX, margin: float = 0.10, max_solutions: int = 12, normals=None, use_widths: bool = True) -> list[Solution]:
    if len(bands) < 3:
        raise ValueError(f"Only {len(bands)} bands. Indexing needs at least 3, better 5.")
    N = np.array([band_normal(b, cam) for b in bands]) if normals is None else np.asarray(normals)
    w = np.sqrt(np.clip([b.snr for b in bands], 1, 12))
    wid = np.array([b.width for b in bands]) * cam.wavelength * cam.per_px * cam.scale
    planes = crystal.band_planes(inv_d_max, min_F)[:MAX_PLANES]
    G, F = np.array([p.normal for p in planes]), np.array([p.F for p in planes])
    exp_w = np.array([2 * band_half_width(p.inv_d, cam.wavelength) for p in planes])
    tol, cand = np.radians(tol_deg), []
    A = np.arccos(np.clip(G[:MAX_START] @ G[:MAX_START].T, -1, 1))
    top = np.argsort(-w)[:7]
    for ii, i in enumerate(top):
        for j in top[:ii]:
            a = angle_between(N[i], N[j])
            if not np.radians(8) < a < np.radians(172):
                continue
            for sgn, ang in ((1, a), (-1, np.pi - a)):
                p, q = np.nonzero(np.abs(A - ang) < 1.5 * tol)
                if len(p):
                    T = _triad(G[p], sgn * G[q])
                    cand.append(np.einsum("ji,njk->nik", _triad(N[i], N[j]), T))
    if not cand:
        return []
    C = np.concatenate(cand)
    best = []
    for part in np.array_split(C, max(1, len(C) // 3000)):
        P = np.einsum("nij,pj->npi", part, G)
        s = _score(P, N, w, wid if use_widths else None, F, exp_w, tol, half_field_px, cam)
        best.append(s)
    S = np.concatenate(best)
    out: list[Solution] = []
    for k in np.argsort(-S)[:4000]:
        if len(out) >= max_solutions or (out and S[k] < out[0].score - margin - 0.08):
            break
        if any(same_orientation(C[k], o.R, crystal.rotations, 2 * tol) for o in out):
            continue
        out.append(_refine(C[k], N, w, wid if use_widths else None, planes, G, F, exp_w, tol, half_field_px, cam))
    out.sort(key=lambda o: -o.score)
    return [o for o in out if o.score > out[0].score - margin]


def _score(P, N, w, wid, F, exp_w, tol, half_px, cam):
    """P: predicted normals, shape (trial, plane, 3)."""
    d = np.arcsin(np.clip(np.linalg.norm(np.cross(N[None, :, None], P[:, None]), axis=-1), 0, 1))       # trial, band, plane
    g = np.exp(-0.5 * (d / (0.8 * tol)) ** 2)
    if wid is not None:
        with np.errstate(invalid="ignore"):
            r = np.abs(np.log(wid[:, None] / exp_w[None]))
        g = g * np.where(np.isfinite(r), 0.75 + 0.25 * np.exp(-0.5 * (r / 0.35) ** 2), 0.9)[None]
    seen = (g * np.sqrt(0.3 + 0.7 * F)).max(2) @ w / w.sum() / np.sqrt(0.3 + 0.7 * np.sort(F)[::-1][: len(w)].mean())
    s = np.abs(P[..., 2])                                            # sine of the distance of the band from the beam
    vis = np.clip(1.2 - np.tan(np.arcsin(np.clip(s, 0, .999))) / (0.6 * half_px * cam.wavelength * cam.per_px), 0, 1) * F ** 1.0
    vis = np.where(F > 0.25, vis, 0)
    found = (vis * g.max(1)).sum(1) / np.maximum(vis.sum(1), 1e-6)
    return np.clip(seen, 0, 1) ** 0.75 * np.clip(found, 0, 1) ** 0.25           # explaining the seen bands counts most


def _refine(R, N, w, wid, planes, G, F, exp_w, tol, half_px, cam) -> Solution:
    for _ in range(3):
        P = G @ R.T
        dot = N @ P.T
        d = np.arccos(np.clip(np.abs(dot), 0, 1))
        k = np.argmin(d + 0.15 * tol * (1 - F)[None], 1)
        m = d[np.arange(len(N)), k] < 1.5 * tol
        if m.sum() < 3:
            break
        sg = np.sign(dot[np.arange(len(N)), k])
        B = (N[m] * (w[m] * sg[m])[:, None]).T @ G[k[m]]
        U, _, Vt = np.linalg.svd(B)
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    P = G @ R.T
    d = np.arccos(np.clip(np.abs(N @ P.T), 0, 1))
    k = np.argmin(d + 0.15 * tol * (1 - F)[None], 1)
    e = d[np.arange(len(N)), k]
    m = e < 1.5 * tol
    score = float(_score(P[None], N, w, wid, F, exp_w, tol, half_px, cam)[0])
    t = np.tan(np.arcsin(np.clip(np.abs(P[:, 2]), 0, .999))) / (cam.wavelength * cam.per_px)
    miss = [planes[q].hkl for q in np.flatnonzero((F > 0.4) & (t < 0.6 * half_px)) if np.sin(d[:, q]).min() > 1.5 * tol]
    return Solution(R, score, float(np.degrees(np.sqrt(np.mean(e[m] ** 2)))) if m.any() else float("nan"),
                    [planes[q].hkl if ok else None for q, ok in zip(k, m)], miss)


def zone_at(R, crystal: Crystal, n_lab, max_index: int = 4, tol_deg: float = 1.5):
    """Lowest-index [uvw] within tol of a direction: what is this pole? None if no simple direction is close."""
    Z = np.array(crystal.low_index_zones(max_index))
    v = unit(Z @ crystal.B_dir.T) @ R.T
    a = np.degrees(angle_between(v, n_lab))
    k = np.flatnonzero(a < tol_deg)
    if not len(k):
        return None
    b = min(k, key=lambda q: (np.abs(Z[q]).sum() + 0.5 * a[q]))
    return tuple(int(i) for i in Z[b]), float(a[b])
