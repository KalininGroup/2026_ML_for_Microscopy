"""Ambiguity Resolution: choose h or P h for every frame from intensities.

Each frame was indexed geometrically, but h and P h (P from the pseudo-symmetry
detector) fit the spot positions almost equally well. The choice is made by
comparing the frame's intensities with a reference merged from *all other*
frames (leave-one-out), under both indexings:

    rho_X = corr(E_frame, E_reference)     X in {A: h, B: P h}

on the reflections where both references exist. E are Wilson-normalised
amplitudes (intensity divided by the mean intensity at that resolution), so
the shared fall-off with resolution does not count as agreement. The margin
of a choice is the z-score of the difference of the two correlations. Assignments are
updated frame by frame (EM with hard assignments) until nothing changes, from
several starts; the solution with the highest total score wins. Finally the
global labelling (all frames flipped or not) is chosen from summed geometric
evidence, because intensities alone cannot tell P from identity globally.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.stats import spearmanr

from .pseudosym import canonical


@dataclass
class FrameData:
    frame: str
    keyA: np.ndarray      # index into the key table under h
    keyB: np.ndarray      # under P h
    z: np.ndarray         # normalised sqrt intensity
    I: np.ndarray


@dataclass
class Decision:
    frame: str
    flip: bool            # True: use P h instead of the geometric h
    margin: float         # z(chosen) - z(other): > 0 means the data back the choice
    confidence: float     # logistic(margin)
    stability: float      # bootstrap agreement with the final choice
    n_overlap: int
    rho_chosen: float
    rho_other: float
    cos_chosen: float
    cos_other: float
    spearman_chosen: float
    spearman_other: float


def _prepare(tables, op, group, min_refl: int = 5, n_bins: int = 10):
    """Keys under both indexings and Wilson-normalised amplitudes E per reflection.

    Intensities fall steeply with resolution in every frame; correlating raw
    intensities would mostly measure that trend. Each frame is first put on a
    common scale, then divided by the mean intensity at its resolution, so the
    correlation only sees what distinguishes h from P h.
    """
    frames, allkeys = [], []
    for t in tables:
        if len(t.I) < min_refl:
            continue
        kA = canonical(t.hkl, group)
        kB = canonical(t.hkl @ np.asarray(op).T, group)
        frames.append((t, kA, kB))
        allkeys += [kA, kB]
    if not frames:
        return [], np.zeros(0, np.int64)
    uniq = np.unique(np.concatenate(allkeys))
    ys, gs = [], []
    for t, _, _ in frames:
        pos = np.clip(t.I, 0, None)
        ys.append(pos / max(pos.mean(), 1e-12))
        gs.append(t.g)
    g_all = np.concatenate(gs)
    edges = np.quantile(g_all, np.linspace(0, 1, n_bins + 1)) if g_all.size else np.array([0, 1])
    edges[-1] += 1e-9
    b_all = np.clip(np.searchsorted(edges, g_all, side="right") - 1, 0, n_bins - 1)
    mean_bin = np.bincount(b_all, weights=np.concatenate(ys), minlength=n_bins) / \
        np.maximum(np.bincount(b_all, minlength=n_bins), 1)
    data = []
    for (t, kA, kB), y in zip(frames, ys):
        b = np.clip(np.searchsorted(edges, t.g, side="right") - 1, 0, n_bins - 1)
        if np.all(t.g == 0):
            b = np.zeros(len(t.g), int)
        e = np.sqrt(y / np.maximum(mean_bin[b], 1e-12))
        sd = e.std()
        z = (e - e.mean()) / sd if sd > 0 else e * 0
        data.append(FrameData(t.frame, np.searchsorted(uniq, kA), np.searchsorted(uniq, kB), z, t.I))
    return data, uniq


def _accumulate(data, flips, K):
    S = np.zeros(K)
    N = np.zeros(K)
    for d, f in zip(data, flips):
        k = d.keyB if f else d.keyA
        np.add.at(S, k, d.z)
        np.add.at(N, k, 1)
    return S, N


def _own(d, flip, K):
    k = d.keyB if flip else d.keyA
    s = np.bincount(k, weights=d.z, minlength=K)
    n = np.bincount(k, minlength=K).astype(float)
    return s, n


def _corr(z, keys, S, N, m=None):
    if m is None:
        m = N[keys] > 0
    n = int(m.sum())
    if n < 6:
        return 0.0, n
    x, r = z[m], S[keys[m]] / N[keys[m]]
    if x.std() == 0 or r.std() == 0:
        return 0.0, n
    return float(np.clip(np.corrcoef(x, r)[0, 1], -0.999, 0.999)), n


def _scores(d, flip, S, N, K):
    """Leave-one-out correlations for keeping (A) and flipping (B) frame d,
    on the reflections where both references exist."""
    s_own, n_own = _own(d, flip, K)
    S2, N2 = S - s_own, N - n_own
    m = (N2[d.keyA] > 0) & (N2[d.keyB] > 0)
    rA, n = _corr(d.z, d.keyA, S2, N2, m)
    rB, _ = _corr(d.z, d.keyB, S2, N2, m)
    return rA, rB, n, m, (S2, N2)


def _margin(r_chosen, r_other, n):
    """z-score of the difference of the two correlations (Fisher transform)."""
    if n < 6:
        return 0.0
    return float((np.arctanh(r_chosen) - np.arctanh(r_other)) * np.sqrt((n - 3) / 2))


def resolve(tables, op, group, n_starts: int = 8, max_sweeps: int = 30, seed: int = 0,
            n_boot: int = 200, geometry: dict | None = None) -> tuple[list[Decision], dict]:
    """tables: IntensityTable list (geometric indexing). geometry: frame -> (chi2_keep, chi2_flip, sigma2)."""
    data, uniq = _prepare(tables, op, group)
    K = len(uniq)
    info = {"n_frames": len(data), "n_unique_keys": int(K)}
    if len(data) < 2:
        return [], {**info, "note": "fewer than 2 frames: nothing to compare"}
    rng = np.random.default_rng(seed)
    best = None
    for start in range(n_starts):
        flips = np.zeros(len(data), bool) if start == 0 else rng.random(len(data)) < 0.5
        S, N = _accumulate(data, flips, K)
        for sweep in range(max_sweeps):
            changed = 0
            for i in rng.permutation(len(data)):
                rA, rB, n, _, (S2, N2) = _scores(data[i], flips[i], S, N, K)
                new = rB > rA if n >= 6 else flips[i]
                if new != flips[i]:
                    changed += 1
                    flips[i] = new
                k = data[i].keyB if new else data[i].keyA
                S, N = S2.copy(), N2.copy()
                np.add.at(S, k, data[i].z)
                np.add.at(N, k, 1)
            if changed == 0:
                break
        total = 0.0
        for i, d in enumerate(data):
            rA, rB, n, _, _ = _scores(d, flips[i], S, N, K)
            total += np.sqrt(max(n - 3, 0)) * np.arctanh(rB if flips[i] else rA)
        if best is None or total > best[0]:
            best = (total, flips.copy(), sweep + 1)
    total, flips, sweeps = best
    info.update({"objective": float(total), "sweeps": int(sweeps), "starts": n_starts})

    # global labelling: intensities are invariant to flipping every frame at once
    global_flip = False
    if geometry:
        keep = flip = 0.0
        for d, f in zip(data, flips):
            if d.frame in geometry:
                c_keep, c_flip, s2 = geometry[d.frame]
                if np.isfinite(c_keep) and np.isfinite(c_flip) and s2 > 0:
                    keep += (c_flip if f else c_keep) / s2
                    flip += (c_keep if f else c_flip) / s2
        info["geometry_delta_chi2"] = float(flip - keep)   # >0 favours current labelling
        global_flip = flip < keep
        if global_flip:
            flips = ~flips
    info["global_flip"] = bool(global_flip)

    # final scores, bootstrap stability
    S, N = _accumulate(data, flips, K)
    out = []
    for i, d in enumerate(data):
        rA, rB, n, m, (S2, N2) = _scores(d, flips[i], S, N, K)
        rc, ro = (rB, rA) if flips[i] else (rA, rB)
        margin = _margin(rc, ro, n)
        agree = []
        idx = np.flatnonzero(m)
        for _ in range(n_boot if idx.size >= 6 else 0):
            j = rng.choice(idx, idx.size)
            a_b, _ = _corr(d.z[j], d.keyA[j], S2, N2, np.ones(j.size, bool))
            b_b, _ = _corr(d.z[j], d.keyB[j], S2, N2, np.ones(j.size, bool))
            agree.append((b_b > a_b) == flips[i])

        def cos(keys):
            if idx.size < 2:
                return np.nan
            x = np.clip(d.I[idx], 0, None)
            r = np.clip(S2[keys[idx]] / N2[keys[idx]], 0, None)
            den = np.linalg.norm(x) * np.linalg.norm(r)
            return float(x @ r / den) if den > 0 else np.nan

        def spear(keys):
            if idx.size < 6:
                return np.nan
            return float(spearmanr(d.z[idx], S2[keys[idx]] / N2[keys[idx]]).statistic)

        kc, ko = (d.keyB, d.keyA) if flips[i] else (d.keyA, d.keyB)
        out.append(Decision(d.frame, bool(flips[i]), margin, float(1 / (1 + np.exp(-margin))),
                            float(np.mean(agree)) if agree else np.nan, int(n), rc, ro,
                            cos(kc), cos(ko), spear(kc), spear(ko)))
    info["n_flipped"] = int(flips.sum())
    return out, info
