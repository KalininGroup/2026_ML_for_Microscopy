"""Probe: graded information weight in place of the binary structure gate in `accumulate`. Offline, no refit.

Run from the repo root: python results/track_a/a2_info_weight_probe.py
Tree scores of the stored model are fixed (its features keep the gate inside `_temporal`); only the step from
per-line scores to p_deg changes. Per line a weight w in [0, 1] says how much the line can tell about the tip;
the score is pooled as m = (A + c*M0) / (B + c), A = lam*A + w*s, B = lam*B + w, p_deg = running max of
sigmoid(m) from FIRST_LINE on. c > 0 pulls m towards M0 where little information has been seen (an adaptive
threshold); lam = 0, c = 0, w = gate is the detector as built.
tau per variant is set from our held-back clean scans only (median over 300 draws of the highest of 10 scans,
7 analytic + 3 sparse, as in a2_smooth_choice.py). Reported: that tau, official val (clean alarms, missed,
premature, latency, the two clean SimuScan bacteria scans), tune / tune_sparse (missed, premature, latency).
Scores are cached in ../HackathonNSF_ext/copilot_data/probe_info_weight.npz (delete after a refit).
"""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from copilot.official import scoring  # first: sets the DLL folder

import json

import numba
import numpy as np

from copilot.detect import tip_event as te
from copilot.features.build import DATA, load
from copilot.features.lines import FEATURES, measure_scan

CACHE = DATA / "probe_info_weight.npz"
KEEP = ("sigma", "relief", "n_tops", "drop2_1", "drop2_2", "drop1_1", "drop1_2")
COLS = [FEATURES.index(k) for k in KEEP]
M0 = -4.0


def scores(arg: tuple[np.ndarray, float]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    F, px = arg
    X = te.temporal_scan(F, px)
    return te.predict(X, te.load_model()["det"])[:, 0].astype(np.float32), X[:, 3] > 0, F[:, COLS]


def official(entry: dict):
    t, r, info = scoring.load_scan(entry)
    px = float(info["pixel_size_nm"])
    return scores((measure_scan(t, r, px).astype(np.float32), px))


def build_cache() -> None:
    sets = {}
    for name in ("clean_calib", "clean_sparse"):  # second halves: never used for fitting (train._data)
        F, _, lab = load(name)
        sets[name] = (F[len(lab) // 2:], lab[len(lab) // 2:])
    for name in ("tune", "tune_sparse"):
        F, _, lab = load(name)
        sets[name] = (F, lab)
    val = scoring.load_entries("val")
    out = {}
    with ProcessPoolExecutor(10) as pool:
        for k, (F, labs) in sets.items():
            r = list(pool.map(scores, [(f, float(lab["pixel_size_nm"])) for f, lab in zip(F, labs)], chunksize=8))
            out[k] = (r, labs)
            print(k, len(r), flush=True)
        out["val"] = (list(pool.map(official, val)), [e["labels"] for e in val])
    np.savez(CACHE, **{f"{k}_{part}": np.stack([x[i] for x in r]) for k, (r, _) in out.items()
                       for i, part in enumerate(("s", "info", "f"))},
             labels=json.dumps({k: labs for k, (_, labs) in out.items()}))


@numba.njit(cache=True)
def pool_scan(s: np.ndarray, w: np.ndarray, lam: float, c: float) -> np.ndarray:
    p = np.zeros(s.size)
    A = B = best = 0.0
    for y in range(s.size):
        A = lam * A + w[y] * s[y]
        B = lam * B + w[y]
        if y >= te.FIRST_LINE and B + c > 0.0:
            m = min(max((A + c * M0) / (B + c), -30.0), 30.0)
            best = max(best, 1.0 / (1.0 + np.exp(-m)))
        p[y] = best
    return p


def weights(kind: str, f: np.ndarray, info: np.ndarray) -> np.ndarray:
    """w (n_scans, n_lines) from the kept measurements; causal (running max over earlier lines only)."""
    sig = np.maximum(f[..., 0], 1e-4)
    g = lambda r: np.clip(np.log(np.maximum(r, 1e-9)) / np.log(10.0), 0.0, 1.0)  # 1x..10x above 6 sigma
    if kind == "gate":
        return info.astype(float)
    if kind == "none":
        return np.ones(info.shape)
    if kind == "relief":
        rel = f[..., 1]
        return g(rel / (6 * sig)) * np.clip(rel / np.maximum.accumulate(rel, axis=1) / 0.3, 0, 1)
    if kind == "top_sharp":   # sharpest two-sided top at 1 px
        return g(f[..., 3] / (6 * sig))
    if kind == "edge_steep":  # steepest 1-px edge
        return g(f[..., 5] / (6 * sig))
    if kind == "tops":
        return np.clip(f[..., 2] / 5.0, 0.0, 1.0)
    if kind == "gate*top":
        return info * g(f[..., 3] / (6 * sig))
    raise ValueError(kind)


def evaluate(P: np.ndarray, labs: list[dict], tau: float) -> dict:
    cls = np.array([lab["degradation_class"] for lab in labs])
    onset = np.array([lab["onset_line"] for lab in labs])
    hit = np.where(P[:, -1] >= tau, np.argmax(P >= tau, axis=1), -1)
    d = cls > 0
    n = P.shape[1]
    lat = np.where(hit[d] >= onset[d], hit[d] - onset[d], n - onset[d])
    return dict(clean=int((hit[~d] >= 0).sum()), n_clean=int((~d).sum()), missed=int((hit[d] < 0).sum()),
                prem=int(((hit[d] >= 0) & (hit[d] < onset[d])).sum()), n_dmg=int(d.sum()),
                med=float(np.median(lat)), mean=float(lat.mean()))


if __name__ == "__main__":
    if not CACHE.exists():
        build_cache()
    a = np.load(CACHE)
    L = json.loads(str(a["labels"]))
    D = {k: (a[f"{k}_s"].astype(float), a[f"{k}_info"], a[f"{k}_f"].astype(float), L[k]) for k in L}
    clean_labs = L["clean_calib"] + L["clean_sparse"]
    src = np.array([lab["sample_source"] == "analytic" for lab in clean_labs])
    rng = np.random.default_rng(0)
    draws = [np.r_[rng.choice(np.flatnonzero(src), 7, replace=False), rng.choice(np.flatnonzero(~src), 3, replace=False)]
             for _ in range(300)]
    vl = L["val"]
    bact = [i for i, lab in enumerate(vl) if lab["degradation_class"] == 0 and lab["sample_category"] == "bacteria"
            and lab["sample_source"] != "analytic"]
    vcls = np.array([lab["degradation_class"] for lab in vl])
    print("weight     lam   c    | tau   | val: clean alarms, missed, prem, lat med | bacteria clean val | val tau>clean: "
          "missed | tune missed, prem, med | tune_sparse missed, prem, med")
    for kind in ("gate", "none", "relief", "top_sharp", "edge_steep", "tops", "gate*top"):
        W = {k: weights(kind, f, info) for k, (s, info, f, _) in D.items()}
        for lam in (0.0, 0.5, 0.9, 0.97):
            for c in (0.0, 0.3, 1.0, 3.0):
                if kind == "gate" and (lam, c) != (0.0, 0.0) and c == 0.0:
                    continue
                P = {k: np.stack([pool_scan(s[i], W[k][i], lam, c) for i in range(len(s))])
                     for k, (s, _, _, _) in D.items()}
                top = np.r_[P["clean_calib"][:, -1], P["clean_sparse"][:, -1]]
                tau = float(np.median([np.nextafter(top[d].max(), 2) for d in draws]))
                v = evaluate(P["val"], vl, tau)
                tv = float(np.nextafter(P["val"][vcls == 0, -1].max(), 2))
                v2 = evaluate(P["val"], vl, tv)
                t, ts = evaluate(P["tune"], D["tune"][3], tau), evaluate(P["tune_sparse"], D["tune_sparse"][3], tau)
                print(f"{kind:10} {lam:4.2f} {c:4.1f} | {tau:.3f} | {v['clean']:2d}/{v['n_clean']} {v['missed']:2d} "
                      f"{v['prem']} {v['med']:5.0f} | {' '.join(f'{P['val'][i, -1]:.3f}' for i in bact)} | "
                      f"{tv:.3f}: {v2['missed']:2d} | {t['missed']:3d} {t['prem']:2d} {t['med']:4.0f} | "
                      f"{ts['missed']:3d} {ts['prem']:2d} {ts['med']:4.0f}", flush=True)
