# -*- coding: utf-8 -*-
"""Unified evaluation utilities for the Challenge 3.10 training modules.

Convention: each module writes `<out>/<name>_<split>.npz` with keys:
  scan_ids : (n,) unicode array
  p        : (n, 1024) float32/float64 per-line degradation score in [0,1]
  optionally cls : (n, 5) class probabilities at the last line (or (n, 1024, 5))

This module scores one or several scores (max / learned fusion) using the official
metrics formulas and the official tau calibration rule (pooled train+val clean peaks).
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

_HERE = Path(__file__).resolve().parent
# Extracted Challenge 3.10 participant package and the training workspace.
EX = Path(os.environ.get("CHALLENGE_PKG", str(_HERE.parents[1] / "participant_package"))).resolve()
WS = Path(os.environ.get("CHALLENGE_WS", str(_HERE.parents[1] / "work_cache"))).resolve()
sys.path.insert(0, str(EX / "code"))
from evaluation import metrics  # noqa: E402

SPLITS = ("train", "val")
HOLDOUT = WS / "synth_holdout"


def manifest(split):
    if split == "holdout":
        return json.load(open(HOLDOUT / "manifest.json", encoding="utf-8"))
    return json.load(open(EX / f"data/release/{split}/manifest_{split}.json", encoding="utf-8"))


def load_preds(path):
    z = np.load(path, allow_pickle=False)
    ids = [str(s) for s in z["scan_ids"]]
    p = np.asarray(z["p"], dtype=np.float64)
    cls = np.asarray(z["cls"], dtype=np.float64) if "cls" in z.files else None
    return ids, p, cls


def by_id(split, ids, p, cls=None):
    man = manifest(split)
    lut = {sid: i for i, sid in enumerate(ids)}
    out_p, out_c = {}, {}
    for e in man:
        sid = e["scan_id"]
        if sid not in lut:
            raise KeyError(f"{sid} missing from predictions")
        i = lut[sid]
        out_p[sid] = p[i]
        if cls is not None:
            out_c[sid] = cls[i]
    return out_p, out_c


def calibrate_pooled(p_by_id, target_far=0.05):
    """Official pooled rule: clean peaks from train (30) + val (10)."""
    peaks = []
    for split in SPLITS:
        for e in manifest(split):
            if int(e["degradation_class"]) == 0:
                peaks.append(float(np.max(p_by_id[split][e["scan_id"]])))
    return metrics.calibrate_threshold(peaks, target_far), peaks


def score_split(split, p, cls=None, tau=None, target_far=0.05):
    """Official-style scoring for one split. cls: dict sid -> (5,) probs at last line; optional."""
    man = manifest(split)
    scans = []
    clean_peaks = []
    for e in man:
        sid = e["scan_id"]
        rec = dict(scan_id=sid, degradation_class=int(e["degradation_class"]),
                   onset_line=int(e["onset_line"]), n_lines=1024,
                   p_deg=np.asarray(p[sid], dtype=np.float64))
        if cls is not None and sid in cls:
            cp = np.asarray(cls[sid], dtype=np.float64)
            rec["final_class_probs"] = cp
        else:
            # provisional: if triggered, split p across 4 classes uniformly (for detection-only scoring)
            rec["final_class_probs"] = None
        scans.append(rec)
    # If no classifier supplied, assign predicted class = argmax of nothing -> use true class only for
    # detection metrics; macro_f1 is then meaningless. Caller should supply cls for F1.
    if cls is None:
        for s in scans:
            s["final_class_probs"] = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    if tau is None:
        peaks = [float(np.max(s["p_deg"])) for s in scans if s["degradation_class"] == 0]
        tau = metrics.calibrate_threshold(peaks, target_far)
    out = metrics.score_scans(scans, tau, target_far)
    return out


def summary_line(name, res):
    o = res["trigger_outcomes_degraded"]
    lat = res["latency_lines"]
    return (f"{name:28s} tau={res['tau']:.6f} FAR={res['false_alarm_rate_clean']:.3f} "
            f"v/p/m={o['valid']}/{o['premature']}/{o['missed']} "
            f"lat mean/med={lat['mean']:.1f}/{lat['median']:.1f} "
            f"macroF1={res['macro_f1']:.4f}")


def latency_hist(res):
    d = [r["latency_lines"] for r in res["per_scan"] if r["degradation_class"] > 0]
    d = np.asarray(d)
    return {f"<={k}": int((d <= k).sum()) for k in (0, 1, 2, 3, 5, 10, 25, 50, 100)}


def per_class_table(res):
    rows = []
    for c in range(1, 5):
        rr = [r for r in res["per_scan"] if r["degradation_class"] == c]
        lat = [r["latency_lines"] for r in rr]
        outcomes = {k: sum(1 for r in rr if r["outcome"] == k) for k in ("valid", "premature", "missed")}
        rows.append(dict(cls=c, n=len(rr), **outcomes, mean=float(np.mean(lat)), median=float(np.median(lat)),
                         le3=sum(1 for r in rr if r["outcome"] == "valid" and r["latency_lines"] <= 3)))
    return rows


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="module name prefix in the output directory")
    ap.add_argument("--out", default=str(Path(__file__).resolve().parent / "out"))
    ap.add_argument("--tau", type=float, default=None)
    args = ap.parse_args()
    out_dir = Path(args.out)
    P = {}
    C = None
    for split in ("train", "val"):
        f = out_dir / f"{args.name}_{split}.npz"
        if not f.exists():
            print("missing", f); continue
        ids, p, cls = load_preds(f)
        P[split], _ = by_id(split, ids, p, None)
    tau, peaks = calibrate_pooled(P)
    if args.tau is not None:
        tau = args.tau
    print(f"pooled clean peaks n={len(peaks)} tau={tau:.8f} top5={sorted(peaks)[-5:]}")
    for split in ("train", "val"):
        if split in P:
            res = score_split(split, P[split], cls=None, tau=tau)
            print(summary_line(f"{args.name} {split}", res))
            print("  hist:", latency_hist(res))
            for row in per_class_table(res):
                print("  ", row)
    if (out_dir / f"{args.name}_holdout.npz").exists():
        ids, p, cls = load_preds(out_dir / f"{args.name}_holdout.npz")
        Ph, _ = by_id("holdout", ids, p, None)
        res = score_split("holdout", Ph, cls=None, tau=tau)
        print(summary_line(f"{args.name} holdout", res))
        print("  hist:", latency_hist(res))
