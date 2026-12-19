# -*- coding: utf-8 -*-
"""Scan-level 4-class degradation classifier trained on synthetic scans.

Uses the v1 synthetic detector's p_deg to get an anchor line y* (first line with
p_deg >= tau_real), then extracts anchor-aligned features from the saved per-line
series. Evaluates on synthetic holdout and real val.
"""
import json, sys, time
from pathlib import Path
import numpy as np
import joblib
from sklearn.ensemble import HistGradientBoostingClassifier

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
WS = HERE.parent
EX = WS / "data" / "extracted"
sys.path.insert(0, str(HERE))
from featlib_synth import build_features  # noqa: E402

MIN_ONSET = 103
TAU_REAL = 0.9894
N_LVL = 12


def nanq(a, q):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(np.quantile(a, q)) if len(a) >= 3 else np.nan


def nanmean(a):
    a = np.asarray(a, float); a = a[np.isfinite(a)]
    return float(a.mean()) if len(a) else np.nan


def cls_features(d, ystar, pitch, ytrig=None):
    """Anchor-aligned scan-level features from per-line arrays."""
    n = len(d["lr"])
    lr = d["lr"].astype(float); levels = d["levels"].astype(float)
    sharp = np.log(np.maximum(d["sharp"].astype(float), 1e-6))
    trdiff = np.log(np.maximum(d["trdiff"].astype(float), 1e-6))
    zstd = np.log(np.maximum(d["zstd"].astype(float), 1e-6))
    sigma = np.log(np.maximum(d["sigma"].astype(float), 1e-6))
    out = {}
    B = slice(0, min(MIN_ONSET, n))
    b_med = nanq(lr[B], 0.5); b_q25 = nanq(lr[B], 0.25); b_q90 = nanq(lr[B], 0.9)
    b_mad = nanq(np.abs(lr[B] - b_med), 0.5)
    b_mad = b_mad if np.isfinite(b_mad) else 0.2
    out["b_med"] = b_med; out["b_fin"] = float(np.isfinite(lr[B]).mean()); out["pitch"] = float(pitch)
    ystar = int(ystar)
    if ystar < 0:
        ystar = 512
    pre_lo = max(0, ystar - 96)
    pre = slice(pre_lo, ystar)
    # anchor-aligned windows after trigger
    wins = [("w1", 0, 16), ("w2", 16, 64), ("w3", 64, 160), ("w4", 160, 400), ("w5", 400, 1024)]
    prev = None
    for nm, a, b in wins:
        sl = slice(min(n, ystar + a), min(n, ystar + b))
        if sl.start >= n or sl.stop - sl.start < 4:
            out[f"{nm}_rise_mean"] = np.nan; out[f"{nm}_rise_q25"] = np.nan
            out[f"{nm}_rise_med"] = np.nan; out[f"{nm}_fin"] = np.nan
            continue
        seg = lr[sl]
        out[f"{nm}_rise_mean"] = nanmean(seg) - b_med
        out[f"{nm}_rise_q25"] = nanq(seg, 0.25) - b_q25
        out[f"{nm}_rise_med"] = nanq(seg, 0.5) - b_med
        out[f"{nm}_fin"] = float(np.isfinite(seg).mean())
    out["jump_vs_growth"] = out.get("w1_rise_mean", np.nan) - out.get("w3_rise_mean", np.nan)
    out["growth_w3_w1"] = out.get("w3_rise_mean", np.nan) - out.get("w1_rise_mean", np.nan)
    out["end_rise_med"] = nanq(lr[max(0, n - 96):], 0.5) - b_med
    out["end_rise_q25"] = nanq(lr[max(0, n - 96):], 0.25) - b_q25
    out["rise_norm_w2"] = (nanmean(lr[min(n, ystar + 16):min(n, ystar + 64)]) - b_med) / b_mad if b_mad > 0 else np.nan
    out["pre_med_minus_base"] = nanq(lr[pre], 0.5) - b_med
    # slope in first 128 lines after trigger (nan-aware least squares on finite)
    seg = lr[ystar:min(n, ystar + 128)]
    idx = np.flatnonzero(np.isfinite(seg))
    if len(idx) >= 8:
        x = idx / 128.0; y = seg[idx]
        out["slope128"] = float(np.polyfit(x, y, 1)[0])
    else:
        out["slope128"] = np.nan
    # level deltas at each rung (post vs early baseline)
    lr_pre_base = levels[B]; lr_post = levels[min(n, ystar + 16):]
    for i in range(N_LVL):
        a = nanmean(lr_post[:, i]); b = nanmean(lr_pre_base[:, i])
        out[f"lev_d_{i}"] = a - b
        out[f"lev_post_{i}"] = a
    # sharp / trdiff / zstd / sigma deltas
    for nm, arr in (("sharp", sharp), ("trdiff", trdiff), ("zstd", zstd), ("sigma", sigma)):
        post = slice(min(n, ystar + 16), n)
        out[f"{nm}_d_base"] = nanmean(arr[post]) - nanmean(arr[B])
        out[f"{nm}_d_pre"] = nanmean(arr[post]) - nanmean(arr[pre])
    out["ystar_frac"] = ystar / 1024.0
    return out


META_KEYS = ("sid", "idx", "cls", "y0", "ystar")


def build_matrix(rows):
    names = [k for k in rows[0] if k not in META_KEYS]
    X = np.array([[r[k] for k in names] for r in rows], dtype=float)
    return X, names


def main():
    t0 = time.time()
    model_det = joblib.load(WS / "synth" / "det_synth_v1_model.joblib")
    metas = [json.loads(l) for l in open(WS / "synth" / "meta.jsonl", encoding="utf-8")]
    syn = []
    for m in metas:
        d = np.load(WS / "synth" / "feat" / f"syn_{m['idx']:05d}.npz")
        X, _ = build_features(d["lr"], d["sharp"], d["trdiff"], d["zstd"], m["pitch"])
        p = model_det.predict_proba(X)[:, 1]
        hits = np.flatnonzero(p >= TAU_REAL)
        ystar = int(hits[0]) if len(hits) else -1
        if int(m["cls"]) == 0:
            syn.append(dict(sid=f"syn_{m['idx']:05d}", idx=m["idx"], cls=0, y0=-1, ystar=ystar)); continue
        f = cls_features(d, ystar if ystar >= 0 else m["onset"], m["pitch"], ystar)
        syn.append(dict(sid=f"syn_{m['idx']:05d}", idx=m["idx"], cls=int(m["cls"]), y0=int(m["onset"]),
                        ystar=ystar, **f))
    tr = [r for r in syn if r["cls"] > 0 and r["ystar"] >= 0 and r["idx"] // 5 % 5 != 4]
    ho = [r for r in syn if r["cls"] > 0 and r["idx"] // 5 % 5 == 4]
    print(f"synth train {len(tr)} holdout {len(ho)} triggered={sum(r['ystar']>=0 for r in ho)}/{len(ho)}", flush=True)
    Xtr, names = build_matrix(tr); ytr = np.array([r["cls"] for r in tr])
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                         min_samples_leaf=12, l2_regularization=1.0, random_state=0)
    clf.fit(Xtr, ytr)
    print("fit", round(time.time() - t0), "s; features", len(names), flush=True)

    # synthetic holdout eval (all degraded; triggered subset)
    trg = [r for r in ho if r["ystar"] >= 0]
    Xho, _ = build_matrix(trg); pred = clf.predict(Xho)
    ytrue = np.array([r["cls"] for r in trg])
    print("\nSYN holdout triggered n=%d" % len(trg))
    print(confusion(ytrue, pred))
    print("  accuracy", round(float((pred == ytrue).mean()), 3))

    # real val
    val_pred_p = np.load(WS / "synth" / "det_synth_v1_val_preds.npz")
    rel = json.load(open(EX / "data/release/val/manifest_val.json", encoding="utf-8"))
    rv = []
    for e in rel:
        d0 = np.load(WS / "cache" / f"val_{e['scan_id']}.npz")
        rich = np.load(WS / "cache" / "rich_val" / f"val_{e['scan_id']}.npz")
        p = val_pred_p[e["scan_id"]]
        hits = np.flatnonzero(p >= TAU_REAL)
        ystar = int(hits[0]) if len(hits) else -1
        dd = {"lr": rich["lr"], "sharp": d0["sharp"], "trdiff": d0["trdiff"], "zstd": d0["zstd"],
              "levels": rich["levels"], "sigma": rich["sigma"]}
        f = cls_features(dd, ystar if ystar >= 0 else e["onset_line"], float(e["pixel_size_nm"]), ystar)
        rv.append(dict(sid=e["scan_id"], cls=int(e["degradation_class"]), y0=int(e["onset_line"]), ystar=ystar, **f))
    # evaluate on all degraded val with trigger; plus overall 5-class macro-F1 on all 50
    def eval_real(rows, title):
        # classes 1..4 among triggered degraded scans
        sub = [r for r in rows if r["cls"] > 0 and r["ystar"] >= 0]
        if sub:
            X, _ = build_matrix(sub); pr = clf.predict(X); yt = np.array([r["cls"] for r in sub])
            print(f"\n{title} triggered degraded n={len(sub)}"); print(confusion(yt, pr)); print("  acc", round(float((pr == yt).mean()), 3))
        # 5-class macro-F1: predicted 0 if ystar<0 else clf(1..4)
        yt5, yp5 = [], []
        for r in rows:
            yt5.append(r["cls"])
            if r["cls"] == 0 or r["ystar"] < 0:
                yp5.append(0)
            else:
                Xr, _ = build_matrix([r]); yp5.append(int(clf.predict(Xr)[0]))
        from sklearn.metrics import f1_score, confusion_matrix
        print(f"  {title} 5-class macro-F1 = {f1_score(yt5, yp5, average='macro'):.4f}  f1 per class = {np.round(f1_score(yt5, yp5, average=None), 3)}")
        print("  5-class confusion true x pred:\n", confusion_matrix(yt5, yp5))
        return yt5, yp5
    eval_real(rv, "REAL VAL")
    # train rows (real) optional: quick sanity
    joblib.dump(clf, WS / "synth" / "cls_synth_big_model.joblib")
    print("elapsed", round(time.time() - t0), "s")


def confusion(yt, yp):
    from sklearn.metrics import confusion_matrix
    cm = confusion_matrix(yt, yp, labels=[1, 2, 3, 4])
    return "  confusion rows=true cols=pred (classes 1..4):\n" + str(cm)


if __name__ == "__main__":
    main()
