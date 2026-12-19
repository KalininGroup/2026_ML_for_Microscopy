"""Validity Layer: every number with an error bar.

- CC1/2 (random half-dataset correlation), overall and per resolution shell.
- Completeness against the full list of unique reflections allowed by the
  cell metric, per shell.
- Theta check: the enumerated reflection list must reproduce the analytic
  lattice theta series, factorised for monoclinic metrics as
  phi(q^{b*^2}) x sum_h q^{delta h^2} theta(q^{c*^2}; shift B h / C)
  (from the Ramanujan theta module of Spectral Identifier). A deficit means
  the hkl table is incomplete.
- Chance-corrected indexing (hit - chance) / (1 - chance) and A/B decision
  stability (bootstrap) per frame, with flags.
"""

from __future__ import annotations

import numpy as np

from .config import Cell
from .merge import Observations
from .pseudosym import canonical


def shells(g: np.ndarray, n: int = 8) -> np.ndarray:
    if g.size == 0:
        return np.array([0.0, 1.0])
    edges = np.quantile(g, np.linspace(0, 1, n + 1))
    edges[-1] += 1e-9
    return edges


def cc_half(frames, keys, obs: Observations, scales: dict, n_shells: int = 8,
            n_rep: int = 10, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    nf, nk = len(frames), len(keys)
    sf = np.array([scales.get(f, 1.0) for f in frames])
    Ic = obs.I / sf[obs.frame]
    w = obs.weight / np.maximum(obs.sigma / sf[obs.frame], 1e-6) ** 2
    g_key = np.bincount(obs.key, weights=obs.g, minlength=nk) / np.maximum(np.bincount(obs.key, minlength=nk), 1)
    edges = shells(g_key, n_shells)
    overall, per = [], []
    for _ in range(n_rep):
        half = rng.random(nf) < 0.5
        h = half[obs.frame]
        means = []
        for sel in (h, ~h):
            W = np.bincount(obs.key[sel], weights=w[sel], minlength=nk)
            J = np.bincount(obs.key[sel], weights=w[sel] * Ic[sel], minlength=nk) / np.maximum(W, 1e-12)
            means.append(np.where(W > 0, J, np.nan))
        a, b = means
        m = np.isfinite(a) & np.isfinite(b)
        overall.append(np.corrcoef(a[m], b[m])[0, 1] if m.sum() > 5 else np.nan)
        row = []
        for lo, hi in zip(edges[:-1], edges[1:]):
            mm = m & (g_key >= lo) & (g_key < hi)
            row.append(np.corrcoef(a[mm], b[mm])[0, 1] if mm.sum() > 5 else np.nan)
        per.append(row)
    per = np.array(per)

    def _nanmean(x):
        x = np.asarray(x, float)
        return float(np.nanmean(x)) if np.isfinite(x).any() else float("nan")

    return {
        "cc_half": _nanmean(overall),
        "cc_half_sd": float(np.nanstd(overall)) if np.isfinite(overall).any() else float("nan"),
        "shells": [{"g_min": float(lo), "g_max": float(hi), "d_max": float(1 / lo) if lo > 0 else None,
                    "d_min": float(1 / hi), "cc_half": _nanmean(per[:, i])}
                   for i, (lo, hi) in enumerate(zip(edges[:-1], edges[1:]))],
    }


def completeness(merged_hkl: np.ndarray, merged_g: np.ndarray, cell: Cell, group,
                 gmax: float, n_shells: int = 8) -> dict:
    H, G = cell.hkl_table(gmax)
    allk = np.unique(canonical(H, group))
    gk = {}
    for k, gv in zip(canonical(H, group), np.linalg.norm(G, axis=1)):
        gk[int(k)] = gv
    g_all = np.array([gk[int(k)] for k in allk])
    have = set(int(k) for k in canonical(merged_hkl, group)) if len(merged_hkl) else set()
    obs = np.array([int(k) in have for k in allk])
    edges = shells(g_all, n_shells)
    return {
        "completeness": float(obs.mean()) if obs.size else 0.0,
        "n_possible": int(obs.size), "n_observed": int(obs.sum()), "g_max": float(gmax),
        "shells": [{"d_min": float(1 / hi), "d_max": float(1 / lo) if lo > 0 else None,
                    "completeness": float(obs[(g_all >= lo) & (g_all < hi)].mean())}
                   for lo, hi in zip(edges[:-1], edges[1:])],
    }


def theta_series(cell: Cell, t: float, n: int = 60) -> float:
    """Analytic lattice theta sum_{hkl} exp(-t |g|^2) via the monoclinic factorisation."""
    Gs = cell.reciprocal_metric
    Aq, b2, Cq, Bq = Gs[0, 0], Gs[1, 1], Gs[2, 2], Gs[0, 2]
    if abs(Gs[0, 1]) > 1e-12 or abs(Gs[1, 2]) > 1e-12:
        raise ValueError("factorisation needs a monoclinic (b unique) metric")
    m = np.arange(-n, n + 1)
    phi = np.exp(-t * b2 * m ** 2).sum()                    # Ramanujan phi(q^{b*^2})
    delta = Aq - Bq ** 2 / Cq
    jac = sum(np.exp(-t * delta * h ** 2) * np.exp(-t * Cq * (m + Bq / Cq * h) ** 2).sum() for h in m)
    return float(phi * jac)


def theta_check(cell: Cell, gmax: float, t: float | None = None) -> dict:
    """Compare the enumerated hkl table with the analytic theta series."""
    t = t or 25.0 / gmax ** 2          # tail beyond gmax is ~exp(-25)
    _, G = cell.hkl_table(gmax)
    enum = 1.0 + np.exp(-t * (G ** 2).sum(1)).sum()          # + the origin
    ana = theta_series(cell, t)
    return {"t": t, "enumerated": float(enum), "analytic": float(ana),
            "relative_deficit": float((ana - enum) / ana)}


def frame_flags(idx_summary: dict, decision, dyn_angle: float = 2.0,
                min_cc: float = 0.3, min_stability: float = 0.8, min_margin: float = 2.0,
                min_overlap: int = 20) -> list[str]:
    flags = []
    if idx_summary.get("chance_corrected", 1) < min_cc:
        flags.append("weak-indexing")
    if idx_summary.get("zone_angle_deg", 90) < dyn_angle:
        flags.append("zone-axis-dynamical")
    if decision is not None:
        if decision.stability < min_stability:
            flags.append("unstable-AB")
        if decision.margin < min_margin:
            flags.append("low-margin-AB")
        if decision.n_overlap < min_overlap:
            flags.append("small-overlap")
        if np.isfinite(decision.spearman_chosen) and np.isfinite(decision.spearman_other) \
                and decision.spearman_chosen < decision.spearman_other:
            flags.append("rank-disagrees")
    return flags


# ---------------------------------------------------------------- global setting
GLIDES = {
    "c": lambda H: H[:, 2] % 2 == 1,            # h0l: l = 2n  (P2_1/c)
    "a": lambda H: H[:, 0] % 2 == 1,            # h0l: h = 2n  (P2_1/a)
    "n": lambda H: (H[:, 0] + H[:, 2]) % 2 == 1,  # h0l: h + l = 2n (P2_1/n)
}


def setting_check(hkl, I, sigma, op, group, glide: str = "c", z_min: float = 3.0) -> dict:
    """Which global labelling (h for every frame, or P h for every frame) obeys the glide absences.

    Flipping every frame at once leaves the intensities just as consistent, so the A/B step
    cannot choose; geometry can only through the small a/c length difference, which a
    slightly elliptical pattern can mask. A glide plane normal to b makes one class of h0l
    reflections absent (odd l for a c glide), and P maps each of them onto a partner that is
    not absent. Within each such pair the absent member must be the weaker one: a Wilcoxon
    signed-rank test on the paired differences, in units of their sigma, decides (z > 0:
    labelling right, z < 0: every frame should flip). This is the only place a space-group
    rule is used, and only for this one global bit.
    """
    H = np.atleast_2d(np.asarray(hkl, dtype=np.int64))
    I, sigma = np.asarray(I, float), np.asarray(sigma, float)
    op = np.asarray(op)
    rule = GLIDES[glide]
    zone = H[:, 1] == 0
    first = zone & rule(H) & ~rule(H @ op.T)        # absent if the labelling is right
    code = canonical(H, group)
    where = {int(c): i for i, c in enumerate(code)}
    d, ia, ib = [], [], []
    for i in np.where(first)[0]:
        j = where.get(int(canonical(H[i:i + 1] @ op.T, group)[0]))
        if j is None or not (np.isfinite(I[i]) and np.isfinite(I[j])):
            continue
        d.append((I[j] - I[i]) / max(np.hypot(sigma[i], sigma[j]), 1e-12))
        ia.append(i)
        ib.append(j)
    d = np.array(d)
    out = {"glide": glide, "n_pairs": int(len(d))}
    if len(d) < 6:
        return {**out, "decided": False, "flip_all": False, "note": "too few h0l pairs"}
    n = len(d)
    ranks = np.empty(n)
    ranks[np.argsort(np.abs(d), kind="stable")] = np.arange(1, n + 1)
    w_plus = ranks[d > 0].sum()
    z = float((w_plus - n * (n + 1) / 4) / np.sqrt(n * (n + 1) * (2 * n + 1) / 24))
    return {**out, "n_absent_weaker": int((d > 0).sum()),
            "mean_i_absent": float(np.mean(I[ia])), "mean_i_partner": float(np.mean(I[ib])),
            "z": z, "decided": abs(z) >= z_min, "flip_all": z <= -z_min}
