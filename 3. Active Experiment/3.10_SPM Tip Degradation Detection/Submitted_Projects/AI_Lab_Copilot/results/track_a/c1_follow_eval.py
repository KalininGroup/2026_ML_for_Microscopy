"""Evaluate the candidate-1 follow probe (c1_follow_probe.py cache) stand-alone and against the existing detector.

Run from the repo root (after c1_follow_probe.py has built its cache):
    F:/Anaconda/envs/microhack/python.exe results/track_a/c1_follow_eval.py
Per score variant: per-line evidence e(y), p = running max of e from line 103, tau = median over 300 draws of the
highest final p of 10 held-back clean scans (7 analytic + 3 sparse). Prints val (clean alarms, missed, premature,
latency median, final score of the two clean SimuScan bacteria scans / tau), tune and tune_sparse, per-class recall
on tune_sparse, then for the best variants: which of the existing detector's val misses (gate pooling, tau 0.883,
probe_info_weight.npz) it finds and the OR of both with tau re-set on the clean draws.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from a2_info_weight_probe import evaluate, pool_scan
from copilot.features.build import DATA

FIRST = 103


def runmax(e: np.ndarray) -> np.ndarray:
    p = e.copy()
    p[:, :FIRST] = 0.0
    return np.maximum.accumulate(p, axis=1)


def window_sum(e: np.ndarray, w: int) -> np.ndarray:
    c = np.cumsum(e, axis=1)
    return c - np.c_[np.zeros((len(e), w)), c[:, :-w]]


def variants(E: np.ndarray) -> dict[str, np.ndarray]:
    """E (scans, lines, levels, variants, 8) -> per-line evidence per score name."""
    out = {}
    for v, vn in ((0, "k6"), (1, "k3")):
        X = E[:, :, :, v]
        out[f"{vn} max zmin"] = X[..., 2].max(axis=2)
        out[f"{vn} sum zmin"] = X[..., 1].sum(axis=2)
        out[f"{vn} max dmin_nm"] = X[..., 3].max(axis=2)
        out[f"{vn} max zmax"] = X[..., 5].max(axis=2)
        out[f"{vn} sum zmax"] = X[..., 4].sum(axis=2)
        out[f"{vn} max slope"] = X[..., 7].max(axis=2)
        out[f"{vn} sum zmin win16"] = window_sum(X[..., 1].sum(axis=2), 16)
        mid = np.minimum(X[..., 2], 3 * X[..., 3])        # z capped by size: step must be big in z and nm
        out[f"{vn} max min(z,3d)"] = mid.max(axis=2)
    return out


def tau_of(top_clean: np.ndarray, draws: list) -> float:
    return float(np.median([np.nextafter(top_clean[d].max(), np.inf) for d in draws]))


if __name__ == "__main__":
    a = np.load(DATA / "c1_follow_lines.npz")
    L = json.loads(str(a["labels"]))
    IDX = json.loads(str(a["index"]))
    names = ("clean_calib", "clean_sparse", "tune", "tune_sparse", "val")
    S = {k: variants(a[k].astype(np.float64)) for k in names}
    clean_labs = L["clean_calib"] + L["clean_sparse"]
    src = np.array([lab["sample_source"] == "analytic" for lab in clean_labs])
    rng = np.random.default_rng(0)
    draws = [np.r_[rng.choice(np.flatnonzero(src), 7, replace=False), rng.choice(np.flatnonzero(~src), 3, replace=False)]
             for _ in range(300)]
    vl = L["val"]
    vcls = np.array([lab["degradation_class"] for lab in vl])
    bact = [i for i, lab in enumerate(vl) if lab["degradation_class"] == 0 and lab["sample_category"] == "bacteria"
            and lab["sample_source"] != "analytic"]
    tscls = np.array([lab["degradation_class"] for lab in L["tune_sparse"]])
    print("score                  | tau     | val: clean, missed, prem, lat | bact/tau | tune miss prem lat | "
          "tune_sparse miss prem lat | tune_sparse recall c1..c4")
    P_all, taus = {}, {}
    for key in S["val"]:
        P = {k: runmax(S[k][key]) for k in names}
        top = np.r_[P["clean_calib"][:, -1], P["clean_sparse"][:, -1]]
        tau = tau_of(top, draws)
        P_all[key], taus[key] = P, tau
        v = evaluate(P["val"], vl, tau)
        t, ts = evaluate(P["tune"], L["tune"], tau), evaluate(P["tune_sparse"], L["tune_sparse"], tau)
        hit = P["tune_sparse"][:, -1] >= tau
        rec = " ".join(f"{hit[tscls == c].mean():.2f}" for c in (1, 2, 3, 4))
        print(f"{key:22} | {tau:7.2f} | {v['clean']:2d}/{v['n_clean']} {v['missed']:2d}/{v['n_dmg']} {v['prem']:2d} "
              f"{v['med']:5.0f} | {' '.join(f'{P['val'][i, -1] / tau:.2f}' for i in bact)} | "
              f"{t['missed']:3d}/{t['n_dmg']} {t['prem']:2d} {t['med']:4.0f} | {ts['missed']:3d}/{ts['n_dmg']} "
              f"{ts['prem']:2d} {ts['med']:4.0f} | {rec}", flush=True)

    # existing detector (gate pooling, as built) from the a2 cache
    b = np.load(DATA / "probe_info_weight.npz")
    Lb = json.loads(str(b["labels"]))
    assert [l["degradation_class"] for l in Lb["val"]] == list(vcls)
    for k in ("tune", "tune_sparse"):
        assert [Lb[k][i]["scan_id"] for i in IDX[k]] == [l["scan_id"] for l in L[k]]
    sel = {"clean_calib": np.array(IDX["clean_calib"]) - 1500, "clean_sparse": np.array(IDX["clean_sparse"]) - 750,
           "tune": np.array(IDX["tune"]), "tune_sparse": np.array(IDX["tune_sparse"]), "val": np.arange(len(vl))}
    Q = {}
    for k in names:
        s, info = b[f"{k}_s"].astype(float), b[f"{k}_info"].astype(float)
        Q[k] = np.stack([pool_scan(s[i], info[i], 0.0, 0.0) for i in sel[k]])
    TAU0 = 0.883
    v0 = evaluate(Q["val"], vl, TAU0)
    miss0 = [i for i in range(len(vl)) if vcls[i] > 0 and Q["val"][i, -1] < TAU0]
    print(f"\nexisting detector at tau {TAU0}: val clean {v0['clean']}/{v0['n_clean']}, missed {v0['missed']}, "
          f"prem {v0['prem']}, lat {v0['med']:.0f}; bacteria {' '.join(f'{Q['val'][i, -1]:.3f}' for i in bact)}")
    topq = np.r_[Q["clean_calib"][:, -1], Q["clean_sparse"][:, -1]]
    t0, ts0 = evaluate(Q["tune"], L["tune"], TAU0), evaluate(Q["tune_sparse"], L["tune_sparse"], TAU0)
    print(f"  same subsets: tune missed {t0['missed']} prem {t0['prem']} | tune_sparse missed {ts0['missed']} "
          f"prem {ts0['prem']} | draws with any clean alarm {np.mean([(topq[d] >= TAU0).any() for d in draws]):.2f}")
    print("its val misses:", [(i, vl[i]["degradation_class"], vl[i]["sample_category"], vl[i]["pixel_size_nm"],
                               vl[i]["onset_line"]) for i in miss0])
    for key in ("k6 max zmin", "k6 sum zmin", "k6 max min(z,3d)", "k3 max zmin", "k6 sum zmin win16", "k6 max zmax"):
        P, tau = P_all[key], taus[key]
        found = []
        for i in miss0:
            h = np.argmax(P["val"][i] >= tau) if P["val"][i, -1] >= tau else -1
            found.append(f"{i}:{'-' if h < 0 else h - vl[i]['onset_line']}")
        # OR of both: alarm when either crosses its own threshold; tau of the new score re-set so that the
        # clean draws keep the same median count of alarms as the existing detector alone
        topq = np.r_[Q["clean_calib"][:, -1], Q["clean_sparse"][:, -1]]
        topn = np.r_[P["clean_calib"][:, -1], P["clean_sparse"][:, -1]]
        for mult in (1.0, 1.5, 2.0):
            t2 = tau * mult
            R = {k: np.maximum(Q[k] / TAU0, P[k] / t2) for k in names}
            vo = evaluate(R["val"], vl, 1.0)
            to, tso = evaluate(R["tune"], L["tune"], 1.0), evaluate(R["tune_sparse"], L["tune_sparse"], 1.0)
            fa = np.mean([(np.maximum(topq[d] / TAU0, topn[d] / t2) >= 1).any() for d in draws])
            print(f"{key:20} misses found (line - onset): {' '.join(found)} | OR at {mult:.1f} tau: val clean "
                  f"{vo['clean']} missed {vo['missed']} prem {vo['prem']} lat {vo['med']:.0f} | tune missed "
                  f"{to['missed']} prem {to['prem']} | tune_sparse missed {tso['missed']} prem {tso['prem']} | "
                  f"draws with any clean alarm {fa:.2f}")
