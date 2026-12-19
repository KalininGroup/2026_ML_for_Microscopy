# -*- coding: utf-8 -*-
"""Scientific-rigor report for 3.10: per-split metrics with scan-level bootstrap CIs,
tau sensitivity, and analytic/non-analytic breakdown.

Usage:
  python rigor_report.py --split val   --run runs/v6_val   --tau 0.9752239588496892
  python rigor_report.py --split train --run runs/train_v6 --tau 0.9752239588496892

Truth reconstruction (for radius/surface RMSE) follows eval_recon.py: analytic surfaces are
regenerated from manifest seeds and SHA-checked; effective radius R_eff=max(R, r_plat).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, confusion_matrix

HERE = Path(__file__).resolve().parent
WS = HERE.parent
EX = WS / "data" / "extracted"
sys.path.insert(0, str(EX / "code"))
sys.path.insert(0, str(HERE))
from simulator import surfaces  # noqa: E402
from evaluation import metrics  # noqa: E402
from eval_recon import true_radius_per_line  # noqa: E402

R0 = 2.0


def manifest(split):
    return json.load(open(EX / f"data/release/{split}/manifest_{split}.json", encoding="utf-8"))


def get_truth(split):
    out = WS / "cache" / f"truth_{split}"
    out.mkdir(parents=True, exist_ok=True)
    rel = manifest(split)
    n_sha = 0
    for e in rel:
        sid = e["scan_id"]
        f = out / f"{sid}.npz"
        if f.exists():
            continue
        R = true_radius_per_line(e).astype(np.float32)
        if e["sample_source"] == "analytic":
            S = surfaces.generate_surface(e["sample_category"], seed=int(e["surface_seed"]),
                                          pixel_size_nm=float(e["pixel_size_nm"]))
            ok = hashlib.sha256(S.astype("<f4").tobytes()).hexdigest() == e.get("surface_sha256", "")
            n_sha += int(ok)
            np.savez(f, surface=S.astype(np.float32), R_true=R, sha_ok=bool(ok))
        else:
            np.savez(f, R_true=R, sha_ok=False)
    return out


def load_rows(split, run_dir, tau):
    rel = manifest(split)
    truth = get_truth(split)
    rows = []
    for e in rel:
        sid = e["scan_id"]
        z = np.load(Path(run_dir) / f"{sid}.npz")
        p = np.asarray(z["p_deg"], float)
        cp = np.asarray(z["class_probs"][-1], float)
        hits = np.flatnonzero(p >= tau)
        trig = int(hits[0]) if hits.size else -1
        cls = int(e["degradation_class"]); y0 = int(e["onset_line"])
        if cls == 0:
            outcome = "false_alarm" if trig >= 0 else "clean_ok"
        elif trig < 0:
            outcome = "missed"
        elif trig < y0:
            outcome = "premature"
        else:
            outcome = "valid"
        pred = 0 if trig < 0 else 1 + int(np.argmax(cp[1:]))
        row = dict(sid=sid, cls=cls, y0=y0, trig=trig, outcome=outcome, pred=pred,
                   pmax=float(p.max()), analytic=(e["sample_source"] == "analytic"),
                   source=e["sample_source"],
                   latency=(None if cls == 0 else
                            (1024 - y0 if outcome in ("missed", "premature") else trig - y0)),
                   p_class=cp.copy())
        if cls > 0:
            t = np.load(truth / f"{sid}.npz")
            if cls in (1, 2):
                row["radius_rmse"] = metrics.radius_rmse(z["tip_radius_per_line"], t["R_true"], y0)
            if e["sample_source"] == "analytic" and "surface" in t.files:
                row["surface_rmse"] = metrics.surface_rmse(z["surface"], t["surface"], y0)
        rows.append(row)
    return rows


def summarize(rows, tau):
    degraded = [r for r in rows if r["cls"] > 0]
    clean = [r for r in rows if r["cls"] == 0]
    outcomes = {k: sum(r["outcome"] == k for r in degraded) for k in ("valid", "premature", "missed")}
    lat = np.array([r["latency"] for r in degraded], float)
    valid_lat = np.array([r["latency"] for r in degraded if r["outcome"] == "valid"], float)
    yt = [r["cls"] for r in rows]; yp = [r["pred"] for r in rows]
    f1 = f1_score(yt, yp, average=None, labels=[0, 1, 2, 3, 4])
    rad = np.array([r["radius_rmse"] for r in rows if r.get("radius_rmse") is not None], float)
    surf = np.array([r["surface_rmse"] for r in rows if r.get("surface_rmse") is not None], float)
    return {
        "n": len(rows), "tau": tau,
        "false_alarm_clean": sum(r["outcome"] == "false_alarm" for r in clean) / max(1, len(clean)),
        "clean_false_alarms": [r["sid"] for r in clean if r["outcome"] == "false_alarm"],
        "clean_peak_max": float(max(r["pmax"] for r in clean)) if clean else None,
        "outcomes": outcomes,
        "latency_mean": float(lat.mean()), "latency_median": float(np.median(lat)),
        "valid_latency_mean": float(valid_lat.mean()) if valid_lat.size else None,
        "valid_latency_median": float(np.median(valid_lat)) if valid_lat.size else None,
        "macro_f1": float(np.mean(f1)), "f1_by_class": [float(x) for x in f1],
        "confusion_true_by_pred": confusion_matrix(yt, yp, labels=[0, 1, 2, 3, 4]).tolist(),
        "radius_rmse_n": int(rad.size), "radius_rmse_mean": float(rad.mean()) if rad.size else None,
        "radius_rmse_median": float(np.median(rad)) if rad.size else None,
        "surface_rmse_n": int(surf.size), "surface_rmse_mean": float(surf.mean()) if surf.size else None,
        "surface_rmse_median": float(np.median(surf)) if surf.size else None,
        "by_source": {
            src: {"n": sum(r["source"] == src for r in rows),
                  "degraded": sum(r["source"] == src and r["cls"] > 0 for r in rows),
                  "valid": sum(r["source"] == src and r["outcome"] == "valid" for r in rows),
                  "premature": sum(r["source"] == src and r["outcome"] == "premature" for r in rows),
                  "missed": sum(r["source"] == src and r["outcome"] == "missed" for r in rows),
                  "false_alarm": sum(r["source"] == src and r["outcome"] == "false_alarm" for r in rows)}
            for src in sorted({r["source"] for r in rows})},
    }


def bootstrap(rows, n_boot=2000, seed=0):
    """Stratified scan-level bootstrap (resample within each true class)."""
    rng = np.random.default_rng(seed)
    byc = {c: [r for r in rows if r["cls"] == c] for c in range(5)}
    out = {k: [] for k in ("valid", "premature", "missed", "latency_mean", "latency_median",
                           "macro_f1", "f1_0", "f1_1", "f1_2", "f1_3", "f1_4",
                           "radius_mean", "radius_median", "surface_mean", "surface_median",
                           "far_clean")}
    for _ in range(n_boot):
        samp = []
        for c in range(5):
            pool = byc[c]
            idx = rng.integers(0, len(pool), size=len(pool))
            samp.extend(pool[i] for i in idx)
        deg = [r for r in samp if r["cls"] > 0]
        cl = [r for r in samp if r["cls"] == 0]
        out["valid"].append(sum(r["outcome"] == "valid" for r in deg))
        out["premature"].append(sum(r["outcome"] == "premature" for r in deg))
        out["missed"].append(sum(r["outcome"] == "missed" for r in deg))
        lat = np.array([r["latency"] for r in deg], float)
        out["latency_mean"].append(lat.mean()); out["latency_median"].append(np.median(lat))
        yt = [r["cls"] for r in samp]; yp = [r["pred"] for r in samp]
        f1 = f1_score(yt, yp, average=None, labels=[0, 1, 2, 3, 4])
        out["macro_f1"].append(float(np.mean(f1)))
        for c in range(5):
            out[f"f1_{c}"].append(float(f1[c]))
        rad = np.array([r["radius_rmse"] for r in deg if r.get("radius_rmse") is not None], float)
        out["radius_mean"].append(rad.mean()); out["radius_median"].append(np.median(rad))
        surf = np.array([r["surface_rmse"] for r in deg if r.get("surface_rmse") is not None], float)
        out["surface_mean"].append(surf.mean()); out["surface_median"].append(np.median(surf))
        out["far_clean"].append(sum(r["outcome"] == "false_alarm" for r in cl) / max(1, len(cl)))
    ci = {}
    for k, v in out.items():
        v = np.asarray(v, float)
        ci[k] = {"mean": float(v.mean()), "p025": float(np.percentile(v, 2.5)), "p975": float(np.percentile(v, 97.5))}
    return ci


def tau_sensitivity():
    """Val outcomes/latency/macro-F1 and pooled clean FAR as a function of tau."""
    ens = np.load(WS / "synth" / "det_ens_data.npz")
    rel = manifest("val")
    curves = {}
    for split in ("train", "val"):
        for k in ens.files:
            if not k.endswith("__p2"):
                continue
            head = k[:-4]
            sp, sid = head.split("__")
            p = np.maximum(ens[head + "__p2"], ens[head + "__p3"]).astype(float)
            curves[(sp, sid)] = dict(p=p, cls=int(ens[head + "__cls"]), y0=int(ens[head + "__y0"]))
    # class probabilities per val scan from runs/v6_val (last line, independent of tau)
    cpv = {}
    for e in rel:
        z = np.load(WS / "runs" / "v6_val" / f"{e['scan_id']}.npz")
        cpv[e["scan_id"]] = np.asarray(z["class_probs"][-1], float)
    clean_peaks = np.array([curves[(sp, sid)]["p"].max() for (sp, sid), r in curves.items() if r["cls"] == 0])
    val_clean_peaks = np.array([curves[("val", e["scan_id"])]["p"].max() for e in rel if e["degradation_class"] == 0])
    taus = [0.967272, 0.9752239588496892, 0.978, 0.98100895173306168, 0.985,
            0.99026736987314212, 0.995, 0.999]
    out = []
    for tau in taus:
        pooled_far = float((clean_peaks >= tau).mean())
        val_far = float((val_clean_peaks >= tau).mean())
        valid = prem = miss = 0; lat = []; yt = []; yp = []
        for e in rel:
            sid = e["scan_id"]; r = curves[("val", sid)]
            cls = int(e["degradation_class"]); y0 = int(e["onset_line"])
            hits = np.flatnonzero(r["p"] >= tau); trig = int(hits[0]) if hits.size else -1
            pred = 0 if trig < 0 else 1 + int(np.argmax(cpv[sid][1:]))
            yt.append(cls); yp.append(pred)
            if cls == 0:
                continue
            if trig < 0:
                miss += 1; lat.append(1024 - y0)
            elif trig < y0:
                prem += 1; lat.append(1024 - y0)
            else:
                valid += 1; lat.append(trig - y0)
        f1 = f1_score(yt, yp, average=None, labels=[0, 1, 2, 3, 4])
        out.append(dict(tau=float(tau), pooled_clean_far=pooled_far, val_clean_far=val_far,
                        pooled_clean_hits=int((clean_peaks >= tau).sum()), n_clean=int(clean_peaks.size),
                        valid=valid, premature=prem, missed=miss,
                        latency_mean=float(np.mean(lat)), latency_median=float(np.median(lat)),
                        macro_f1=float(np.mean(f1))))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--run", default=str(WS / "runs" / "v6_val"))
    ap.add_argument("--tau", type=float, default=0.9752239588496892)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--out", default="")
    args = ap.parse_args()
    rows = load_rows(args.split, args.run, args.tau)
    rep = {"split": args.split, "run": str(args.run), "summary": summarize(rows, args.tau)}
    if args.bootstrap:
        rep["bootstrap_ci95"] = bootstrap(rows, n_boot=args.bootstrap)
    if args.sensitivity:
        rep["tau_sensitivity"] = tau_sensitivity()
    text = json.dumps(rep, indent=1)
    if args.out:
        Path(args.out).write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
