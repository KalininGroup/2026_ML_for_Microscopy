# -*- coding: utf-8 -*-
"""Train the synthetic degradation detector HistGBDT (det_synth_v3) on generated scans.

The trained HistGradientBoostingClassifier is exported to NumPy arrays with
submission_v7/export_gbdt.py (see the export snippet at the bottom of this file).
Training needs scikit-learn and (optionally) joblib; inference does not.

Inputs:
  --synth-dir     directory produced by training/synth_gen.py: meta.jsonl + feat/syn_XXXXX.npz
  --package-root  extracted Challenge 3.10 participant package (for data/release/{train,val} manifests)
  --cache-dir     optional per-line feature caches for the public train/val scans:
                    <cache-dir>/{split}_{scan_id}.npz           keys: sharp, trdiff, zstd, lr, levels, sigma
                    <cache-dir>/rich_{split}/{split}_{scan_id}.npz keys: lr, levels, sigma
                  If absent, synthetic-holdout metrics are still computed and the real-scan
                  evaluation is skipped.
  --out           output .joblib path (default: work/synth/det_synth_v3_model.joblib)

Usage:
    python training/train_synth_det3.py --synth-dir work/synth \
        --package-root /path/to/extracted_package --cache-dir work/cache --out work/synth/det_v3.joblib
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from featlib_synth import build_features  # noqa: E402
from featlib_levels import build_level_features  # noqa: E402


def all_features(lr, sharp, trdiff, zstd, levels, sigma, pitch):
    X1, n1 = build_features(lr, sharp, trdiff, zstd, pitch)
    X2, n2 = build_level_features(levels, sigma)
    return np.hstack([X1, X2]).astype(np.float32), n1 + n2


def calibrate(peaks, target=0.05):
    peaks = np.sort(np.asarray(peaks, float))[::-1]
    allowed = int(np.floor(target * len(peaks) + 1e-12))
    return float(np.nextafter(peaks[allowed], np.inf)) if allowed < len(peaks) else 1e9


def evaluate(preds, scans, tau, detail=False):
    clean_peaks = [float(preds[s["sid"]][103:].max()) for s in scans if s["cls"] == 0]
    far = float(np.mean(np.array(clean_peaks) >= tau)) if clean_peaks else float("nan")
    lat = []
    valid = prem = miss = 0
    by = {}
    for s in scans:
        if s["cls"] == 0:
            continue
        p = preds[s["sid"]]
        hits = np.flatnonzero(p >= tau)
        y0 = s["y0"]
        if len(hits) == 0:
            lat.append(1024 - y0)
            miss += 1
            out = "miss"
        elif hits[0] < y0:
            lat.append(1024 - y0)
            prem += 1
            out = "prem"
        else:
            lat.append(int(hits[0]) - y0)
            valid += 1
            out = "valid"
        by.setdefault(s["cls"], []).append((out, lat[-1]))
    res = dict(tau=round(float(tau), 4), far=round(far, 3), mean=round(float(np.mean(lat)), 1),
               median=round(float(np.median(lat)), 1), valid=valid, prem=prem, miss=miss)
    if detail:
        for c, v in sorted(by.items()):
            res[f"cls{c}"] = dict(mean=round(float(np.mean([x[1] for x in v])), 1),
                                  kinds={k: sum(1 for x in v if x[0] == k) for k in ("valid", "prem", "miss")})
    return res


def main():
    ap = argparse.ArgumentParser(description="Train the synthetic detector HistGBDT (det_synth_v3)")
    ap.add_argument("--synth-dir", default="work/synth", help="output directory of training/synth_gen.py")
    ap.add_argument("--package-root", default=None, help="extracted participant package (optional; for real scans)")
    ap.add_argument("--cache-dir", default="work/cache", help="per-line feature cache directory (optional)")
    ap.add_argument("--out", default="work/synth/det_synth_v3_model.joblib")
    args = ap.parse_args()

    t0 = time.time()
    synth_dir = Path(args.synth_dir)
    cache_dir = Path(args.cache_dir)
    metas = [json.loads(line) for line in open(synth_dir / "meta.jsonl", encoding="utf-8")]
    scans = []
    names = None
    for m in metas:
        d = np.load(synth_dir / "feat" / f"syn_{m['idx']:05d}.npz")
        X, names = all_features(d["lr"], d["sharp"], d["trdiff"], d["zstd"], d["levels"], d["sigma"], m["pitch"])
        scans.append(dict(sid=f"syn_{m['idx']:05d}", cls=int(m["cls"]), y0=int(m["onset"]), X=X, idx=int(m["idx"])))
    # Scan-level split: idx // 5 % 5 == 4 is held out (class balanced).
    tr = [s for s in scans if s["idx"] // 5 % 5 != 4]
    ho = [s for s in scans if s["idx"] // 5 % 5 == 4]
    print(f"scans {len(scans)} features={names and len(names)}; feature build {time.time() - t0:.0f}s", flush=True)

    def stack(sc):
        Xs, ys = [], []
        for s in sc:
            X = s["X"][103::2]
            y = np.zeros(len(X), np.int8)
            if s["cls"] != 0:
                y[max(0, s["y0"] - 103) // 2:] = 1
            Xs.append(X)
            ys.append(y)
        return np.vstack(Xs), np.concatenate(ys)

    Xtr, ytr = stack(tr)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=63,
                                           min_samples_leaf=200, l2_regularization=1.0, random_state=0,
                                           early_stopping=False)
    model.fit(Xtr, ytr)
    print("fit", round(time.time() - t0), "s", flush=True)

    def pred(sc):
        out = {}
        for s in sc:
            p = model.predict_proba(s["X"])[:, 1].copy()
            p[:103] = 0.0
            out[s["sid"]] = p
        return out

    p_ho = pred(ho)
    tau_syn = calibrate([p_ho[s["sid"]].max() for s in ho if s["cls"] == 0])
    print("SYN holdout:", evaluate(p_ho, ho, tau_syn, True), flush=True)

    # ---- optional: score the public train/val scans if their feature caches are available ----
    def load_real(split):
        if args.package_root is None:
            return []
        ex = Path(args.package_root)
        manifest = ex / f"data/release/{split}/manifest_{split}.json"
        if not manifest.exists():
            return []
        rel = json.load(open(manifest, encoding="utf-8"))
        out = []
        for e in rel:
            sid = e["scan_id"]
            px = float(e["pixel_size_nm"])
            d0p = cache_dir / f"{split}_{sid}.npz"
            rich_p = cache_dir / f"rich_{split}" / f"{split}_{sid}.npz"
            if not (d0p.exists() and rich_p.exists()):
                continue
            d0 = np.load(d0p)
            rich = np.load(rich_p)
            X, _ = all_features(rich["lr"], d0["sharp"], d0["trdiff"], d0["zstd"], rich["levels"], rich["sigma"], px)
            out.append(dict(sid=sid, cls=int(e["degradation_class"]), y0=int(e["onset_line"]), X=X))
        return out

    val = load_real("val")
    train = load_real("train")
    res_val = res_train = None
    if val:
        print("real train loaded", len(train), "val loaded", len(val), flush=True)
        ptr, pva = pred(train), pred(val)
        clean_ids = [s["sid"] for s in train if s["cls"] == 0] + [s["sid"] for s in val if s["cls"] == 0]
        both = {**ptr, **pva}
        tau = calibrate([both[s].max() for s in clean_ids])
        print("REAL tau(40 clean) =", round(tau, 6), flush=True)
        res_val = evaluate(pva, val, tau, True)
        print("REAL VAL  :", res_val, flush=True)
        if len(train):
            res_train = evaluate(ptr, train, tau, True)
            print("REAL TRAIN:", res_train, flush=True)
    else:
        tau = tau_syn

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    import joblib
    joblib.dump({"model": model, "names": names}, out_path)
    metrics = {"n_features": len(names), "tau": tau, "val": res_val, "train": res_train,
               "syn_ho": evaluate(p_ho, ho, tau_syn, True)}
    json.dump(metrics, open(out_path.with_suffix(".metrics.json"), "w", encoding="utf-8"), indent=1,
              ensure_ascii=False)
    print("saved", out_path, "| done", round(time.time() - t0), "s", flush=True)
    print("Export to NumPy arrays for submission_v7/:\n"
          "  from export_gbdt import export_hgb, save\n"
          "  save(export_hgb(model), 'det_synth_v3_model.npz')\n"
          "  (run with submission_v7/ on PYTHONPATH; see submission_v7/export_gbdt.py for the exact API)",
          flush=True)


if __name__ == "__main__":
    main()
