"""Probe (candidate 2): tip damage is irreversible within a scan, so a sharp line after a sharpness drop is
evidence against damage. Refit with and without "recovery" features; offline, from cached measurements.

Run from the repo root:  F:/Anaconda/envs/microhack/python.exe results/track_a/c2_irrev_probe.py
  stages (cached in ../HackathonNSF_ext/copilot_data/c2_*): val measurements, fit rows, both refits, scores.
  Delete a c2_* file to redo that stage. OMP threads are capped at 4.

New features (`irrev_scan`), per drop d in drop2_h, drop1_h for h = 1, 2, 4, 8 px, l = log(max(drop, 1e-3)),
updated only on informative lines (the same gate as `tip_event._temporal`), held on other lines; n counts
informative lines:
  rec_k   = max(l over the last k informative lines) - max(l over all informative lines before them), k = 8, 32, 128
            (0 while there are no earlier lines).  >= 0 means the recent lines were as sharp as anything before.
  since   = informative lines since l last came within 0.2 (log units) of its running max (inclusive).
Arms: "base" = the 168 temporal features of tip_event (same code path, same hyperparameters as train.fit,
smooth 1 like the stored model); "irrev" = base + the 32 new columns. Each arm is evaluated with the gate
(accumulate over informative lines) and without (every line moves p_deg), rows in the format of
a2_info_weight_probe.py, tau by its rule.
"""
from __future__ import annotations

import os

os.environ.setdefault("OMP_NUM_THREADS", "4")

import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from copilot.official import scoring  # first: sets the DLL folder

import numba
import numpy as np

from a2_info_weight_probe import evaluate, pool_scan
from copilot.detect import tip_event as te
from copilot.detect.train import VISIBLE_NM, fit_trees
from copilot.features.build import DATA, load
from copilot.features.lines import FEATURES, measure_scan

# --phase P (default 0): detection rows from line FIRST_LINE + (i + P) % 6; P != 0 writes caches with suffix _pP
PHASE = int(sys.argv[sys.argv.index("--phase") + 1]) if "--phase" in sys.argv else 0
SUF = f"_p{PHASE}" if PHASE else ""
VAL = DATA / "c2_val_measurements.npz"
ROWS = DATA / f"c2_rows{SUF}.npz"
MODEL = {arm: DATA / f"c2_model_{arm}{SUF}.npz" for arm in ("base", "irrev")}
SCORES = DATA / f"c2_scores{SUF}.npz"
DROP_COLS = np.array([FEATURES.index(f"{k}_{h}") for k in ("drop2", "drop1") for h in (1, 2, 4, 8)])
WINDOWS = (8, 32, 128)
N_NEW = len(DROP_COLS) * (len(WINDOWS) + 1)
NEAR = 0.2


@numba.njit(cache=True)
def irrev_scan(F: np.ndarray, cols: np.ndarray) -> np.ndarray:
    """Recovery features (n_lines, 4 * len(cols)) of one scan; causal, same gate as tip_event._temporal."""
    nd = cols.size
    ring = np.zeros((128, nd))
    prior = np.full((3, nd), -1e9)
    runmax = np.full(nd, -1e9)
    since = np.zeros(nd)
    x = np.zeros(4 * nd)
    out = np.empty((F.shape[0], 4 * nd), np.float32)
    relmax = 0.0
    n = 0
    wins = (8, 32, 128)
    for y in range(F.shape[0]):
        sigma, relief = F[y, 0], F[y, 2]
        relmax = max(relmax, relief)
        if relief > 0.3 * relmax and relief > 6.0 * sigma and relief > 0.0:
            for d in range(nd):
                l = math.log(max(F[y, cols[d]], 1e-3))
                ring[n % 128, d] = l
                runmax[d] = max(runmax[d], l)
                since[d] = 0.0 if l >= runmax[d] - 0.2 else since[d] + 1.0
                for j in range(3):
                    k = wins[j]
                    if n - k >= 0:
                        prior[j, d] = max(prior[j, d], ring[(n - k) % 128, d])
                    rec = -1e9
                    for i in range(min(k, n + 1)):
                        rec = max(rec, ring[(n - i) % 128, d])
                    x[j * nd + d] = rec - prior[j, d] if prior[j, d] > -1e8 else 0.0
                x[3 * nd + d] = since[d]
            n += 1
        out[y] = x
    return out



@numba.njit(cache=True)
def predict_scan(X: np.ndarray, feat, thr, left, right, value, roots, base) -> np.ndarray:
    """First tree output per row (the detection score)."""
    s = np.empty(X.shape[0])
    o = np.empty(base.size)
    for i in range(X.shape[0]):
        te._trees(X[i], feat, thr, left, right, value, roots, base, o)
        s[i] = o[0]
    return s


def features(F: np.ndarray, px: float) -> np.ndarray:
    """base (168) + new (32) columns, float32."""
    return np.hstack([te.temporal_scan(F, px), irrev_scan(F.astype(np.float64), DROP_COLS)])


def _val_one(entry: dict) -> np.ndarray:
    t, r, info = scoring.load_scan(entry)
    return measure_scan(t, r, float(info["pixel_size_nm"])).astype(np.float32)


def build_val() -> None:
    val = scoring.load_entries("val")
    with ProcessPoolExecutor(4) as pool:
        F = np.stack(list(pool.map(_val_one, val)))
    np.savez(VAL, F=F, labels=json.dumps([e["labels"] for e in val]))


def build_rows() -> None:
    """Detection rows as train._rows (every sixth line from FIRST_LINE), on FIT_LISTS + first halves of CLEAN_LISTS."""
    Xd, yd = [], []
    for name in ("train", "train_sparse", "clean_calib", "clean_sparse"):
        F, vis, labels = load(name)
        if name.startswith("clean"):
            F, vis, labels = F[:len(labels) // 2], vis[:len(labels) // 2], labels[:len(labels) // 2]
        for i, lab in enumerate(labels):  # list sizes are multiples of 6, so i % 6 matches train._rows
            X = features(F[i], float(lab["pixel_size_nm"]))
            lines = np.arange(te.FIRST_LINE + (i + PHASE) % 6, X.shape[0], 6)
            seen = np.maximum.accumulate(vis[i]) > VISIBLE_NM
            cls, onset = lab["degradation_class"], lab["onset_line"]
            keep = lines[(lines < onset) | seen[lines]] if cls else lines
            Xd.append(X[keep]), yd.append(seen[keep])
        print(name, len(labels), flush=True)
        del F, vis
    np.savez(ROWS, X=np.concatenate(Xd), y=np.concatenate(yd))


def fit_arm(arm: str) -> None:
    with np.load(ROWS) as a:
        X, y = a["X"], a["y"]
    if arm == "base":
        X = X[:, :len(te.NAMES)]
    print(f"fit {arm}: {X.shape}, {y.mean():.2f} positive", flush=True)
    t0 = time.time()
    det = fit_trees(X, y, max_iter=300, learning_rate=0.1, max_leaf_nodes=31, min_samples_leaf=200,
                    l2_regularization=1.0)
    np.savez(MODEL[arm], *det)
    print(f"fit {arm}: {time.time() - t0:.0f} s", flush=True)


def _score_set(F: np.ndarray, labs: list[dict], models: dict) -> dict:
    out = {f"{arm}_s": np.empty(F.shape[:2]) for arm in models} | {"info": np.empty(F.shape[:2], bool)}
    for i, lab in enumerate(labs):
        X = features(F[i], float(lab["pixel_size_nm"])).astype(np.float64)
        out["info"][i] = X[:, 3] > 0
        for arm, det in models.items():
            out[f"{arm}_s"][i] = predict_scan(np.ascontiguousarray(X[:, :len(te.NAMES)] if arm == "base" else X), *det)
    return out


def build_scores() -> None:
    models = {}
    for arm in MODEL:
        with np.load(MODEL[arm]) as a:
            models[arm] = tuple(np.ascontiguousarray(a[f"arr_{i}"]) for i in range(7))
    sets = {}
    for name in ("clean_calib", "clean_sparse"):  # second halves: held back for tau
        F, _, lab = load(name)
        sets[name] = (F[len(lab) // 2:], lab[len(lab) // 2:])
        del F
    for name in ("tune", "tune_sparse"):
        F, _, lab = load(name)
        sets[name] = (F, lab)
    with np.load(VAL) as a:
        sets["val"] = (a["F"], json.loads(str(a["labels"])))
    res = {}
    for k, (F, labs) in sets.items():
        for part, arr in _score_set(F, labs, models).items():
            res[f"{k}_{part}"] = arr.astype(np.float32) if arr.dtype != bool else arr
        print("scored", k, len(labs), flush=True)
    np.savez(SCORES, **res, labels=json.dumps({k: labs for k, (_, labs) in sets.items()}))


def report() -> None:
    a = np.load(SCORES)
    L = json.loads(str(a["labels"]))
    clean_labs = L["clean_calib"] + L["clean_sparse"]
    src = np.array([lab["sample_source"] == "analytic" for lab in clean_labs])
    rng = np.random.default_rng(0)
    draws = [np.r_[rng.choice(np.flatnonzero(src), 7, replace=False), rng.choice(np.flatnonzero(~src), 3, replace=False)]
             for _ in range(300)]
    vl = L["val"]
    vcls = np.array([lab["degradation_class"] for lab in vl])
    bact = [i for i, lab in enumerate(vl) if lab["degradation_class"] == 0 and lab["sample_category"] == "bacteria"
            and lab["sample_source"] != "analytic"]
    cats = sorted({lab["sample_category"] for lab in clean_labs})
    print("arm   gate | tau   | val: clean alarms, missed, prem, lat med | bacteria clean val | val tau>clean: "
          "missed | tune missed, prem, med | tune_sparse missed, prem, med")
    medians = {}
    for arm in MODEL:
        for gate in (True, False):
            P = {}
            for k in L:
                s, info = a[f"{k}_{arm}_s"].astype(float), a[f"{k}_info"]
                P[k] = np.stack([pool_scan(s[i], info[i].astype(float), 0.0, 0.0) if gate else te.accumulate(s[i], 1)
                                 for i in range(len(s))])
            top = np.r_[P["clean_calib"][:, -1], P["clean_sparse"][:, -1]]
            medians[(arm, gate)] = [float(np.median(top[[lab["sample_category"] == c for lab in clean_labs]]))
                                    for c in cats]
            tau = float(np.median([np.nextafter(top[d].max(), 2) for d in draws]))
            v = evaluate(P["val"], vl, tau)
            tv = float(np.nextafter(P["val"][vcls == 0, -1].max(), 2))
            v2 = evaluate(P["val"], vl, tv)
            t, ts = evaluate(P["tune"], L["tune"], tau), evaluate(P["tune_sparse"], L["tune_sparse"], tau)
            print(f"{arm:5} {'gate' if gate else 'none'} | {tau:.3f} | {v['clean']:2d}/{v['n_clean']} {v['missed']:2d} "
                  f"{v['prem']} {v['med']:5.0f} | {' '.join(f'{P['val'][i, -1]:.3f}' for i in bact)} | "
                  f"{tv:.3f}: {v2['missed']:2d} | {t['missed']:3d} {t['prem']:2d} {t['med']:4.0f} | "
                  f"{ts['missed']:3d} {ts['prem']:2d} {ts['med']:4.0f}", flush=True)
    print("\nmedian final p_deg of held-back clean scans per scene kind:")
    print("arm   gate  " + " ".join(f"{c[:13]:>13}" for c in cats))
    for (arm, gate), m in medians.items():
        print(f"{arm:5} {'gate' if gate else 'none'}  " + " ".join(f"{x:13.3f}" for x in m))


if __name__ == "__main__":
    t0 = time.time()
    if not VAL.exists():
        build_val()
        print(f"val measured {time.time() - t0:.0f} s", flush=True)
    if not ROWS.exists() and not all(m.exists() for m in MODEL.values()):
        build_rows()
        print(f"rows built {time.time() - t0:.0f} s", flush=True)
    for arm in MODEL:
        if not MODEL[arm].exists():
            fit_arm(arm)
    if not SCORES.exists():
        build_scores()
        print(f"scored {time.time() - t0:.0f} s", flush=True)
        if PHASE and ROWS.exists():
            ROWS.unlink()  # 1.4 GB; models are kept
    report()
