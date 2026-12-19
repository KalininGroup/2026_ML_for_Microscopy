"""Probe: lower the confidence per scan by its own clean start. Offline, no refit, cached scores.

Run from the repo root: python results/track_a/a2_baseline_probe.py   (after a2_info_weight_probe.py built its cache)
Every onset lies at line 103 or later, so lines before 103 are clean in every scan. Their tree scores show how
damaged this scene looks with a good tip. Variant: m = s - b, b = a statistic of s over informative lines
[Y0, 103), then p_deg = running max of sigmoid(EMA_lam(m)) from line 103 on; tau again from our clean scans only.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np

from a2_info_weight_probe import CACHE, evaluate, pool_scan
from copilot.detect import tip_event as te

if __name__ == "__main__":
    a = np.load(CACHE)
    L = json.loads(str(a["labels"]))
    D = {k: (a[f"{k}_s"].astype(float), a[f"{k}_info"]) for k in L}
    clean_labs = L["clean_calib"] + L["clean_sparse"]
    src = np.array([lab["sample_source"] == "analytic" for lab in clean_labs])
    rng = np.random.default_rng(0)
    draws = [np.r_[rng.choice(np.flatnonzero(src), 7, replace=False), rng.choice(np.flatnonzero(~src), 3, replace=False)]
             for _ in range(300)]
    vl = L["val"]
    vcls = np.array([lab["degradation_class"] for lab in vl])
    bact = [i for i, lab in enumerate(vl) if lab["degradation_class"] == 0 and lab["sample_category"] == "bacteria"
            and lab["sample_source"] != "analytic"]
    print("baseline   Y0  scale lam  | tau   | val: clean alarms, missed, prem, lat med | bacteria clean val | "
          "val tau>clean: missed | tune missed, prem, med | tune_sparse missed, prem, med")
    for stat in ("none", "median", "q90", "max"):
        for y0 in ((0,) if stat == "none" else (32, 64)):
            for scale in ((False,) if stat == "none" else (False, True)):
                for lam in (0.0, 0.9):
                    P = {}
                    for k, (S, I) in D.items():
                        out = []
                        for s, info in zip(S, I):
                            m = s.copy()
                            if stat != "none":
                                e = s[y0:te.FIRST_LINE][info[y0:te.FIRST_LINE]]
                                e = e if e.size else s[y0:te.FIRST_LINE]
                                b = {"median": np.median, "q90": lambda v: np.quantile(v, 0.9), "max": np.max}[stat](e)
                                m = (s - b) / (np.std(e) + 0.5 if scale else 1.0)
                            out.append(pool_scan(m, info.astype(float), lam, 0.0))
                        P[k] = np.stack(out)
                    top = np.r_[P["clean_calib"][:, -1], P["clean_sparse"][:, -1]]
                    tau = float(np.median([np.nextafter(top[d].max(), 2) for d in draws]))
                    v = evaluate(P["val"], vl, tau)
                    tv = float(np.nextafter(P["val"][vcls == 0, -1].max(), 2))
                    v2 = evaluate(P["val"], vl, tv)
                    t, ts = evaluate(P["tune"], L["tune"], tau), evaluate(P["tune_sparse"], L["tune_sparse"], tau)
                    vals = " ".join(f"{P['val'][i, -1]:.3f}" for i in bact)
                    print(f"{stat:8} {y0:4d} {scale!s:5} {lam:4.2f} | {tau:.3f} | {v['clean']:2d}/{v['n_clean']} "
                          f"{v['missed']:2d} {v['prem']} {v['med']:5.0f} | {vals} | {tv:.3f}: {v2['missed']:2d} | "
                          f"{t['missed']:3d} {t['prem']:2d} {t['med']:4.0f} | {ts['missed']:3d} {ts['prem']:2d} "
                          f"{ts['med']:4.0f}", flush=True)
