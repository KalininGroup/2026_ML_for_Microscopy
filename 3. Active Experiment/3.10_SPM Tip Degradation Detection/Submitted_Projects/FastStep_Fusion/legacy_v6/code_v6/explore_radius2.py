# -*- coding: utf-8 -*-
"""Per-line tip radius regressor trained on synthetic class 1-2 scans; evaluated
with the official metric (RMSE over post-onset lines) on synthetic holdout and real val."""
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
WS = HERE.parent
EX = WS / "data" / "extracted"


def radius_features(lr, sharp, zstd, pitch):
    lr = np.asarray(lr, float)
    n = len(lr)
    S = pd.Series(lr)
    fin = np.isfinite(lr).astype(float)
    out = {}
    b = lr[:103][np.isfinite(lr[:103])]
    for q in (0.25, 0.5, 0.75):
        v = float(np.quantile(b, q)) if len(b) >= 5 else np.nan
        out[f"lref_{q}"] = np.full(n, np.exp(v))
    out["pitch"] = np.full(n, float(pitch))
    out["b_fin"] = np.full(n, float(fin[:103].mean()))
    A_ref = float(out["lref_0.5"][0])
    first = True
    for w in (32, 64, 128):
        r = S.rolling(w, center=True, min_periods=max(4, w // 8))
        for q in (0.25, 0.5, 0.75):
            lrq = r.quantile(q).to_numpy()
            out[f"lr_{w}_{q}"] = lrq
            if q in (0.25, 0.5):
                A = np.exp(lrq)
                out[f"A_{w}_{q}"] = A
                if q == 0.25:
                    out[f"D_{w}"] = A - A_ref
        out[f"fin_{w}"] = pd.Series(fin).rolling(w, center=True, min_periods=1).mean().to_numpy()
    # scan-level summaries
    D64 = out["D_64"]
    A64 = out["A_64_0.25"]
    for nm, arr in (("D64", D64), ("A64", A64), ("lr64", out["lr_64_0.25"])):
        mx = np.nanmax(arr) if np.isfinite(arr).any() else np.nan
        out[f"max_{nm}"] = np.full(n, mx)
        out[f"max_minus_{nm}"] = mx - arr if np.isfinite(mx) else np.full(n, np.nan)
    # sharp / zstd relative change (centered)
    for nm, arr in (("sharp", sharp), ("zstd", zstd)):
        la = np.log(np.maximum(np.asarray(arr, float), 1e-6))
        s = pd.Series(la)
        bm = float(np.nanmedian(la[:103]))
        out[f"{nm}_d64"] = s.rolling(64, center=True, min_periods=8).mean().to_numpy() - bm
    names = list(out.keys())
    X = np.column_stack([np.asarray(out[k], float) for k in names])
    return X, names


def eval_scan_rmse(pred, Rt, y0):
    sel = np.arange(len(Rt)) >= y0
    pred = np.asarray(pred, float)[sel]; truth = np.asarray(Rt, float)[sel]
    m = np.isfinite(pred)
    if m.sum() < 0.5 * len(pred):
        pred = np.where(m, pred, 2.0)
    return float(np.sqrt(np.mean((pred - truth) ** 2)))


def main():
    t0 = time.time()
    metas = [json.loads(l) for l in open(WS / "synth" / "meta.jsonl", encoding="utf-8")]
    rows = []
    for m in metas:
        if m["cls"] not in (1, 2):
            continue
        d = np.load(WS / "synth" / "feat" / f"syn_{m['idx']:05d}.npz")
        X, names = radius_features(d["lr"], d["sharp"], d["zstd"], m["pitch"])
        rows.append(dict(idx=m["idx"], cls=m["cls"], pitch=m["pitch"], on=int(m["onset"]),
                         X=X.astype(np.float32), Rt=d["R_true"].astype(np.float32)))
    tr = [r for r in rows if r["idx"] // 5 % 5 != 4]
    ho = [r for r in rows if r["idx"] // 5 % 5 == 4]
    print(f"synth cls1-2 scans: train {len(tr)} holdout {len(ho)} features {len(names)}", flush=True)

    # mask: drop pre-onset lines from training (label is trivially 2 there and pollutes)
    Xs, ys = [], []
    for r in tr:
        on = r["on"]
        Xs.append(r["X"][on::2]); ys.append(r["Rt"][on::2])
    Xtr = np.vstack(Xs); ytr = np.concatenate(ys)
    print("train matrix", Xtr.shape, flush=True)
    model = HistGradientBoostingRegressor(max_iter=300, learning_rate=0.06, max_leaf_nodes=63,
                                          min_samples_leaf=200, l2_regularization=1.0, random_state=0)
    t1 = time.time(); model.fit(Xtr, ytr); print("fit", round(time.time() - t1), "s", flush=True)

    def report(pool_rows, tag):
        by = {}
        for r in pool_rows:
            pred = model.predict(r["X"]); pred = np.clip(pred, 2.0, 80.0)
            rm = eval_scan_rmse(pred, r["Rt"], r["on"])
            by.setdefault(r["cls"], []).append(rm)
        out = {c: (len(v), float(np.mean(v)), float(np.median(v))) for c, v in by.items()}
        allv = [x for v in by.values() for x in v]
        print(f"[{tag}] per-scan radius RMSE: n={len(allv)} mean {np.mean(allv):.2f} median {np.median(allv):.2f} | " +
              " ".join(f"c{c}: n={n} mean={m:.2f} med={md:.2f}" for c, (n, m, md) in sorted(out.items())), flush=True)
        return allv
    ho_rm = report(ho, "synth holdout")

    # ---- real val
    rel = json.load(open(EX / "data/release/val/manifest_val.json", encoding="utf-8"))
    vr = []
    for e in rel:
        c = int(e["degradation_class"])
        if c not in (1, 2):
            continue
        sid = e["scan_id"]
        d0 = np.load(WS / "cache" / f"val_{sid}.npz")
        t = np.load(WS / "cache" / "truth" / f"val_{sid}.npz")
        X, _ = radius_features(d0["lr"], d0["sharp"], d0["zstd"], float(e["pixel_size_nm"]))
        vr.append(dict(sid=sid, cls=c, pitch=float(e["pixel_size_nm"]), on=int(e["onset_line"]),
                       X=X.astype(np.float32), Rt=t["R_true"].astype(np.float32)))
    by = {}
    for r in vr:
        pred = np.clip(model.predict(r["X"]), 2.0, 80.0)
        rm = eval_scan_rmse(pred, r["Rt"], r["on"])
        by.setdefault(r["cls"], []).append((r["sid"], rm))
        print(f"  val {r['sid'][-3:]} cls{r['cls']} p={r['pitch']} RMSE={rm:.2f}", flush=True)
    allv = [x for v in by.values() for _, x in v]
    print(f"REAL VAL: n={len(allv)} mean {np.mean(allv):.2f} median {np.median(allv):.2f} (baseline 12.07 / 9.58)", flush=True)
    for c, v in sorted(by.items()):
        a = np.array([x for _, x in v]); print(f"  c{c}: mean {a.mean():.2f} median {np.median(a):.2f}")
    import joblib
    joblib.dump({"model": model, "names": names}, WS / "synth" / "radius_v1_model.joblib")
    print("elapsed", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
