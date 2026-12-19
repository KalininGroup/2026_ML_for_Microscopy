"""C3 probe, step 2: does next-line prediction surprise separate tip changes from scene changes?

Run from the repo root (after c3_nextline_signals.py has built its cache):
    F:/Anaconda/envs/microhack/python.exe results/track_a/c3_nextline_eval.py
Per variant: per-line causal evidence -> p = running max from line 103 -> tau = median over 300 draws of the
highest final score of 10 held-back clean scans (7 analytic + 3 sparse), as in a2_info_weight_probe.py, but on
the c3 subset (clean_calib 1500..1699, clean_sparse 750..849). Prints val / tune / tune_sparse results, per
class found counts, and the complementarity with the existing tree detector (probe_info_weight.npz, gate
pooling = the detector as built), alone and combined (max of the two after each is scaled to its own tau).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from a2_info_weight_probe import evaluate, pool_scan
from c3_nextline_signals import CACHE, NAMES
from copilot.features.build import DATA

FIRST = 103
IX = {k: i for i, k in enumerate(NAMES)}


def causal_median(x: np.ndarray, w: int) -> np.ndarray:
    """Median of x over lines y-w..y-1 (per scan), 0-padded history shortened at the start."""
    out = np.zeros_like(x)
    for y in range(1, x.shape[1]):
        out[:, y] = np.median(x[:, max(0, y - w):y], axis=1)
    return out


def evidence(X: np.ndarray, kind: str) -> np.ndarray:
    """(n_scans, n_lines) per-line evidence from the cached signals; larger = more surprising."""
    g = lambda k: X[..., IX[k]].astype(float)
    if kind in ("vanish", "vanish_lin", "chg", "appear"):
        return g(kind)
    if kind == "vanish-appear":
        return g("vanish") - g("appear")
    if kind == "vanish*struct":  # vanished share weighted by how much structure there was (catastrophic loss)
        ns = g("n_struct")
        prev = np.concatenate([ns[:, :1], ns[:, :-1]], 1)
        return g("vanish") * np.clip(prev / 300.0, 0, 1)
    if kind in ("e1", "e1s", "elin4", "elin8"):  # surprise relative to the scan's own recent surprise
        e = g(kind)
        return e / np.maximum(causal_median(e, 64), 0.05)
    if kind == "relief_drop":  # fraction of the recent line relief lost
        rel = g("relief")
        ref = causal_median(rel, 32)
        return np.clip(1 - rel / np.maximum(ref, 1e-6), 0, 1)
    if kind == "-dcontrast":
        return -g("dcontrast")
    raise ValueError(kind)


def running(ev: np.ndarray, ema: float = 0.0) -> np.ndarray:
    e = ev.copy()
    if ema:
        for y in range(1, e.shape[1]):
            e[:, y] = ema * e[:, y - 1] + (1 - ema) * ev[:, y]
    e[:, :FIRST] = -np.inf
    return np.maximum(np.maximum.accumulate(e, axis=1), -1e9)


def tau_of(P: dict, clean_labs: list, draws: list) -> float:
    top = np.r_[P["clean_calib"][:, -1], P["clean_sparse"][:, -1]]
    return float(np.median([np.nextafter(top[d].max(), np.inf) for d in draws]))


def report(tag: str, P: dict, L: dict, tau: float, bact: list, grat: int) -> dict:
    v = evaluate(P["val"], L["val"], tau)
    vc = np.array([lab["degradation_class"] for lab in L["val"]])
    fv = P["val"][:, -1] >= tau
    per = " ".join(f"{int(fv[vc == c].sum())}/{int((vc == c).sum())}" for c in (1, 2, 3, 4))
    t, ts = evaluate(P["tune"], L["tune"], tau), evaluate(P["tune_sparse"], L["tune_sparse"], tau)
    out = []
    for k in ("tune", "tune_sparse"):
        c = np.array([lab["degradation_class"] for lab in L[k]])
        f = P[k][:, -1] >= tau
        out.append(" ".join(f"{int(f[c == j].sum())}/{int((c == j).sum())}" for j in (1, 2, 3, 4)))
    print(f"{tag:22} tau {tau:9.3f} | val {v['clean']}/{v['n_clean']} miss {v['missed']:2d}/{v['n_dmg']} prem "
          f"{v['prem']} lat {v['med']:4.0f} | bact {' '.join(f'{P['val'][i, -1]:.3g}' for i in bact)} grat "
          f"{P['val'][grat, -1]:.3g} | cls {per} | tune {t['clean']}/{t['n_clean']} miss {t['missed']} prem "
          f"{t['prem']} lat {t['med']:.0f} [{out[0]}] | sparse {ts['clean']}/{ts['n_clean']} miss {ts['missed']} "
          f"prem {ts['prem']} lat {ts['med']:.0f} [{out[1]}]", flush=True)
    return v


def main() -> None:
    a = np.load(CACHE)
    L = json.loads(str(a["labels"]))
    X = {k: a[f"{k}_x"] for k in L}
    clean_labs = L["clean_calib"] + L["clean_sparse"]
    src = np.array([lab["sample_source"] == "analytic" for lab in clean_labs])
    rng = np.random.default_rng(0)
    draws = [np.r_[rng.choice(np.flatnonzero(src), 7, replace=False), rng.choice(np.flatnonzero(~src), 3, replace=False)]
             for _ in range(300)]
    vl = L["val"]
    bact = [i for i, lab in enumerate(vl) if lab["degradation_class"] == 0 and lab["sample_category"] == "bacteria"
            and lab["sample_source"] != "analytic"]
    grat = [i for i, lab in enumerate(vl) if lab["degradation_class"] == 4 and lab["sample_category"] == "grating"
            and lab["pixel_size_nm"] == 5.0][0]

    # existing tree detector on the same scans (gate pooling = as built)
    b = np.load(DATA / "probe_info_weight.npz")
    sub = {"clean_calib": slice(0, 200), "clean_sparse": slice(0, 100), "tune": slice(0, 200),
           "tune_sparse": slice(0, 200), "val": slice(None)}
    T = {k: np.stack([pool_scan(s.astype(float), i.astype(float), 0.0, 0.0)
                      for s, i in zip(b[f"{k}_s"][sub[k]], b[f"{k}_info"][sub[k]])]) for k in L}
    print("evidence / pooling       | val clean alarms, missed, premature, latency median | final score: 2 clean "
          "SimuScan bacteria, grating 5 nm debris | val found per class 1-4 | tune | tune_sparse")
    tau_t = tau_of(T, clean_labs, draws)
    report("tree (subset tau)", T, L, tau_t, bact, grat)
    report("tree (tau 0.883)", T, L, 0.883, bact, grat)

    results = {}
    for kind in ("vanish", "vanish_lin", "vanish*struct", "vanish-appear", "chg", "e1", "e1s", "elin4", "elin8",
                 "relief_drop", "-dcontrast"):
        for ema in (0.0, 0.5):
            P = {k: running(evidence(x, kind), ema) for k, x in X.items()}
            tau = tau_of(P, clean_labs, draws)
            report(f"{kind} ema{ema}", P, L, tau, bact, grat)
            results[(kind, ema)] = (P, tau)

    # complementarity and combination with the tree detector
    vcls = np.array([lab["degradation_class"] for lab in vl])
    miss_t = (vcls > 0) & (T["val"][:, -1] < 0.883)
    print("\ntree val misses at 0.883:", [(i, vl[i]["degradation_class"], vl[i]["sample_category"],
                                          vl[i]["pixel_size_nm"]) for i in np.flatnonzero(miss_t)])
    lt = lambda p: np.log(np.clip(p, 1e-9, 1 - 1e-9) / (1 - np.clip(p, 1e-9, 1 - 1e-9)))
    for key in (("vanish", 0.0), ("vanish*struct", 0.0), ("chg", 0.0), ("e1s", 0.0), ("elin4", 0.0),
                ("relief_drop", 0.0)):
        P, tau = results[key]
        found = np.flatnonzero(miss_t & (P["val"][:, -1] >= tau))
        print(f"{key[0]:14} finds tree misses {found.tolist()}")
        C = {k: np.maximum(lt(T[k]) - lt(np.full(1, 0.883)), np.log(np.maximum(P[k], 1e-9) / tau)) for k in L}
        report(f"max(tree,{key[0]})", C, L, tau_of(C, clean_labs, draws), bact, grat)


if __name__ == "__main__":
    main()
