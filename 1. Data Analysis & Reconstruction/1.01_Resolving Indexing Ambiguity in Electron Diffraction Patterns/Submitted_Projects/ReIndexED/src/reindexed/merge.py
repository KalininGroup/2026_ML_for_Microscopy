"""Physics-aware Merging: one intensity per unique reflection, with sigma.

- Reindexing: frames flagged by the ambiguity layer use P h.
- Lorentz-precession correction (Gjonnes et al. 1998): during precession a
  reflection at distance g from the axis crosses the Ewald sphere with speed
  proportional to g sqrt(1 - (g / 2 R0)^2), R0 = k sin(phi), so the kinematic
  intensity is I_obs * L(g) with L = g sqrt(1 - (g / 2 R0)^2).
- Partial reflections (|s| close to the precession band edge) are dropped.
- Frames close to a low-index zone axis are strongly dynamical: down-weighted.
- Robust per-frame scale factors (alternating least squares with Huber
  weights), then weighted merging. Equivalent reflections are merged under the
  exact symmetry of the lattice metric (2/m here), or Friedel pairs only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .config import Experiment
from .pseudosym import canonical, decode


@dataclass
class Observations:
    frame: np.ndarray     # (n,) int frame index
    key: np.ndarray       # (n,) int index into keys
    I: np.ndarray
    sigma: np.ndarray
    g: np.ndarray
    weight: np.ndarray


@dataclass
class Merged:
    hkl: np.ndarray
    I: np.ndarray
    sigma: np.ndarray
    multiplicity: np.ndarray
    g: np.ndarray
    scales: dict          # frame name -> scale factor


def lorentz_precession(g: np.ndarray, exp: Experiment) -> np.ndarray:
    x = np.clip(g / (2 * exp.r0), 0, 1)
    return g * np.sqrt(1 - x ** 2)


def collect(tables, decisions: dict, op, group, exp: Experiment, lorentz: bool = True,
            max_s_ratio: float = 0.9, dynamical: dict | None = None, dyn_weight: float = 0.5,
            min_isig: float = -3.0):
    frames, rows = [], []
    for t in tables:
        if t.frame not in decisions:
            continue
        flip = decisions[t.frame]
        hkl = t.hkl @ np.asarray(op).T if flip else t.hkl
        m = (t.s_ratio <= max_s_ratio) & np.isfinite(t.I) & np.isfinite(t.sigma) & (t.sigma > 0)
        m &= t.g < 2 * exp.r0 * 0.98
        m &= t.I / t.sigma > min_isig
        if m.sum() == 0:
            continue
        L = lorentz_precession(t.g[m], exp) / lorentz_precession(np.array([0.5]), exp) if lorentz else 1.0
        w = np.full(m.sum(), dyn_weight if dynamical and dynamical.get(t.frame) else 1.0)
        fi = len(frames)
        frames.append(t.frame)
        rows.append((np.full(m.sum(), fi), canonical(hkl[m], group), t.I[m] * L, t.sigma[m] * L, t.g[m], w))
    if not rows:
        return frames, np.zeros(0, np.int64), None
    f, k, I, s, g, w = (np.concatenate(c) for c in zip(*rows))
    keys, kidx = np.unique(k, return_inverse=True)
    return frames, keys, Observations(f.astype(int), kidx, I, s, g, w)


def scale_and_merge(frames, keys, obs: Observations, n_iter: int = 15, huber: float = 3.0):
    nf, nk = len(frames), len(keys)
    # initial scale: mean positive intensity per frame
    pos = np.clip(obs.I, 0, None)
    sf = np.bincount(obs.frame, weights=pos, minlength=nf) / np.maximum(np.bincount(obs.frame, minlength=nf), 1)
    sf = np.where(sf > 0, sf, 1.0)
    sf /= np.median(sf)
    rw = np.ones_like(obs.I)
    for _ in range(n_iter):
        Ic = obs.I / sf[obs.frame]
        sc = obs.sigma / sf[obs.frame]
        w = obs.weight * rw / np.maximum(sc, 1e-6) ** 2
        J = np.bincount(obs.key, weights=w * Ic, minlength=nk) / np.maximum(np.bincount(obs.key, weights=w, minlength=nk), 1e-12)
        # scale per frame: I_fh ~ s_f J_h
        wj = obs.weight * rw / np.maximum(obs.sigma, 1e-6) ** 2
        num = np.bincount(obs.frame, weights=wj * obs.I * J[obs.key], minlength=nf)
        den = np.bincount(obs.frame, weights=wj * J[obs.key] ** 2, minlength=nf)
        new = np.where(den > 0, num / np.maximum(den, 1e-12), sf)
        new = np.where(new > 0, new, sf)
        new /= np.median(new)
        # robust weights (Huber) on normalised residuals
        res = (obs.I / new[obs.frame] - J[obs.key]) / np.maximum(obs.sigma / new[obs.frame], 1e-6)
        rw = np.where(np.abs(res) <= huber, 1.0, huber / np.maximum(np.abs(res), 1e-12))
        if np.allclose(new, sf, rtol=1e-4):
            sf = new
            break
        sf = new
    Ic = obs.I / sf[obs.frame]
    sc = obs.sigma / sf[obs.frame]
    w = obs.weight * rw / np.maximum(sc, 1e-6) ** 2
    W = np.bincount(obs.key, weights=w, minlength=nk)
    J = np.bincount(obs.key, weights=w * Ic, minlength=nk) / np.maximum(W, 1e-12)
    n = np.bincount(obs.key, minlength=nk)
    s_int = 1 / np.sqrt(np.maximum(W, 1e-12))
    # External error from the scatter about the weighted mean, with the same weights as the
    # mean. Unweighted scatter would let a nearly blank frame (scale close to 0, so I/scale is
    # huge but its weight is tiny) set sigma for every reflection it touches.
    dev = np.bincount(obs.key, weights=w * (Ic - J[obs.key]) ** 2, minlength=nk)
    s_ext = np.sqrt(dev / np.maximum(W, 1e-12) / np.maximum(n - 1, 1))
    sig = np.where(n > 1, np.maximum(s_int, s_ext), s_int)
    g = np.bincount(obs.key, weights=obs.g, minlength=nk) / np.maximum(n, 1)
    return Merged(decode(keys), J, sig, n, g, {f: float(s) for f, s in zip(frames, sf)})


def write_hklf4(path, merged: Merged, max_value: float = 9999.0) -> float:
    """SHELX HKLF 4 file (3I4, 2F8.2). Intensities are rescaled to fit; returns the factor.

    Rows with a non-finite intensity or sigma are skipped; sigma is capped so the
    fixed-width columns never overflow.
    """
    ok = np.isfinite(merged.I) & np.isfinite(merged.sigma)
    top = np.max(np.abs(merged.I[ok])) if ok.any() else 1.0
    f = max_value / top if top > 0 else 1.0
    hkl, I, sig = merged.hkl[ok], merged.I[ok] * f, merged.sigma[ok] * f
    order = np.lexsort((hkl[:, 2], hkl[:, 1], hkl[:, 0]))
    with open(path, "w", encoding="ascii") as fh:
        for i in order:
            h, k, l = (int(v) for v in hkl[i])
            fh.write(f"{h:4d}{k:4d}{l:4d}{I[i]:8.2f}{min(max(sig[i], 0.01), 99999.99):8.2f}\n")
        fh.write(f"{0:4d}{0:4d}{0:4d}{0:8.2f}{0:8.2f}\n")
    return float(f)
