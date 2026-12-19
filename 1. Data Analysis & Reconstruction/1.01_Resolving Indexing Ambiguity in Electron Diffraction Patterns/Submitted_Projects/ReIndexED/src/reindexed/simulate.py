"""Synthetic serial ED frames with a known answer, for tests and demos.

Each frame is a random crystal orientation. Reflection intensities come from a
random, 2/m-symmetric "structure" (Wilson statistics with a resolution falloff,
and the P2_1/c absences),
optionally with a chosen correlation between I(h) and I(P h), so the indexing
ambiguity is as hard as in the real data. Nothing here is used by the pipeline.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from . import pseudosym
from .config import Cell, Experiment
from .index import excitation


def structure(cell: Cell, group, op, gmax: float = 1.6, pair_corr: float = 0.12,
              b_factor: float = 3.0, seed: int = 0, absences: bool = True) -> dict:
    """Random intensities per canonical key (2/m-symmetric).

    pair_corr mixes I(h) and I(P h); with the resolution falloff, the default 0.12 gives
    corr(I(h), I(P h)) of about 0.35, close to the 0.36 seen in X-ray data of aspirin.
    """
    rng = np.random.default_rng(seed)
    H, G = cell.hkl_table(gmax)
    keys = pseudosym.canonical(H, group)
    uk, first = np.unique(keys, return_index=True)
    base = rng.exponential(1.0, len(uk))
    kp = pseudosym.canonical(H[first] @ np.asarray(op).T, group)
    j = np.searchsorted(uk, kp)
    j = np.where((j < len(uk)) & (uk[np.minimum(j, len(uk) - 1)] == kp), j, -1)
    # mix each pair (i, j) once: I_j <- a I_i + (1-a) I_j  (a from the target correlation)
    a = float(np.clip(pair_corr, 0, 0.95))
    w = a / (a + np.sqrt(1 - a ** 2))     # corr(b_i, w b_i + (1-w) b_j) = a
    I = base.copy()
    for i in range(len(uk)):
        if j[i] > i:
            I[j[i]] = w * base[i] + (1 - w) * base[j[i]]
    g = np.linalg.norm(G[first], axis=1)
    I *= np.exp(-b_factor * g ** 2 / 2)
    if absences:            # P2_1/c: h0l with odd l (c glide) and 0k0 with odd k (2_1 screw)
        Hf = H[first]
        I[(Hf[:, 1] == 0) & (Hf[:, 2] % 2 == 1)] = 0.0
        I[(Hf[:, 0] == 0) & (Hf[:, 2] == 0) & (Hf[:, 1] % 2 == 1)] = 0.0
    return dict(zip(uk.tolist(), I.tolist()))


def frame(R: np.ndarray, cell: Cell, exp: Experiment, intens: dict, group, rng,
          center=(250.3, 262.7), counts: float = 4000.0, background: float = 3.0,
          profile_sigma: float = 1.8, beam: float = 2e5, dyn_noise: float = 0.15,
          ellipticity: float = 0.0, ellipse_angle_deg: float = 0.0):
    """One uint32 frame plus the true (x, y, hkl, I) of every excited reflection."""
    ny, nx = exp.shape
    gmax = 0.98 * min(np.hypot(*exp.shape) / 2 * exp.calibration, 2 * exp.r0)
    H, Gc = cell.hkl_table(gmax)
    g = Gc @ R.T
    s, tol = excitation(g, exp)
    exc = np.abs(s) < tol
    H, g, s, tol = H[exc], g[exc], s[exc], tol[exc]
    # elliptical distortion of the projector system: stretch by (1 +- e/2) along/across the axis
    t = np.radians(ellipse_angle_deg)
    Rt = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    D = Rt @ np.diag([1 + ellipticity / 2, 1 - ellipticity / 2]) @ Rt.T
    xy = np.asarray(center) + (g[:, :2] / exp.calibration) @ D.T
    inside = (xy[:, 0] > 4) & (xy[:, 0] < nx - 5) & (xy[:, 1] > 4) & (xy[:, 1] < ny - 5)
    H, xy, s, tol = H[inside], xy[inside], s[inside], tol[inside]
    keys = pseudosym.canonical(H, group)
    I = np.array([intens.get(int(k), 0.0) for k in keys]) * np.clip(1 - (s / tol) ** 2, 0, 1)
    I *= np.exp(rng.normal(0, dyn_noise, len(I)))      # dynamical / partiality noise
    yy, xx = np.mgrid[0:ny, 0:nx]
    r = np.hypot(xx - center[0], yy - center[1])
    img = background + 40 * np.exp(-r / 25) + beam * np.exp(-r ** 2 / (2 * 3.0 ** 2))
    for (x, y), a in zip(xy, I * counts):
        x0, y0 = int(round(x)), int(round(y))
        sl = (slice(max(y0 - 6, 0), y0 + 7), slice(max(x0 - 6, 0), x0 + 7))
        img[sl] += a / (2 * np.pi * profile_sigma ** 2) * np.exp(
            -((xx[sl] - x) ** 2 + (yy[sl] - y) ** 2) / (2 * profile_sigma ** 2))
    img = rng.poisson(img).astype(np.uint32)
    img[exp.gap_mask()] = 0
    return img, {"xy": xy, "hkl": H, "I": I}


def dataset(folder, n_frames: int = 40, cell: Cell | None = None, exp: Experiment | None = None,
            pair_corr: float = 0.12, seed: int = 0, n_empty: int = 0, counts: float = 4000.0,
            dyn_noise: float = 0.15, ellipticity: float = 0.0, ellipse_angle_deg: float = 0.0,
            beam_jitter_px: float = 0.0) -> dict:
    """Write n_frames TIFFs to folder; returns the truth (orientation and spots per frame)."""
    import tifffile

    cell = cell or Cell()
    exp = exp or Experiment()
    group = pseudosym.metric_symmetry(cell)
    op = pseudosym.detect(cell, exp=exp)[0].matrix
    intens = structure(cell, group, op, pair_corr=pair_corr, seed=seed)
    rng = np.random.default_rng(seed + 1)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    truth = {"intensities": intens, "frames": {}}
    for i in range(n_frames + n_empty):
        name = f"sim{i:04d}"
        R = Rotation.random(random_state=rng.integers(1 << 31)).as_matrix()
        c = (250.3, 262.7) + rng.normal(0, beam_jitter_px, 2) if beam_jitter_px else (250.3, 262.7)
        img, info = frame(R, cell, exp, intens if i < n_frames else {}, group, rng, center=tuple(c),
                          counts=counts, dyn_noise=dyn_noise, ellipticity=ellipticity,
                          ellipse_angle_deg=ellipse_angle_deg)
        if info is not None:
            info["center"] = np.asarray(c, float)
        tifffile.imwrite(folder / f"{name}.tif", img)
        truth["frames"][name] = {"R": R, **info} if i < n_frames else {"R": R}
    return truth


def score(session, truth: dict, tol_px: float = 1.5) -> dict:
    """Per frame: does the final labelling (after the A/B decision) match the true hkl?"""
    from scipy.spatial import cKDTree

    group = session.merge_group
    per = {}
    for f, d in session.decisions.items():
        t = truth["frames"].get(f)
        r = session.results.get(f)
        if t is None or r is None or r.table is None or len(t.get("xy", [])) == 0:
            continue
        tab = r.table
        good = tab.I / tab.sigma > 3
        if good.sum() < 3:
            continue
        dist, j = cKDTree(t["xy"]).query(np.column_stack([tab.x, tab.y])[good])
        m = dist < tol_px
        if m.sum() < 3:
            continue
        hkl = tab.hkl[good][m]
        final = hkl @ session.op.T if d.flip else hkl
        same = pseudosym.canonical(final, group) == pseudosym.canonical(t["hkl"][j[m]], group)
        per[f] = bool(same.mean() > 0.5)
    vals = np.array(list(per.values()))
    acc = float(vals.mean()) if vals.size else float("nan")
    return {"frames_scored": int(vals.size), "absolute_accuracy": acc,
            "consistency": float(max(acc, 1 - acc)) if vals.size else float("nan"), "per_frame": per}
