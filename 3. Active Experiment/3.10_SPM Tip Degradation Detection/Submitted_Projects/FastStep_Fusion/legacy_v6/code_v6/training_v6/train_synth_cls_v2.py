# -*- coding: utf-8 -*-
"""Classifier v2: consistent anchor rule for training, offline eval and deployment.

Anchor rule (deployed in detector_v6):
    ystar = first y >= 103 with det-v1 p_deg(y) >= 0.9894
            else argmax_{y >= 103} det-v1 p_deg(y)
  * y < 103 is ignored (spec bounds onset to lines 103..921; online/offline features
    agree for y >= 100; offline features at y < 100 use future rows).
  * every degraded scan gets an anchor (the v1 classifier trained only on scans with a
    det-v1 hit and used a constant 512 fallback at deployment).

Train on all degraded synthetic scans of the training scenes (1600 total -> 1280 degraded);
evaluate on synthetic holdout (400 scans -> 320 degraded) and on real val (50 scans) using
the same anchor rule with v5's p_deg curves at tau = 0.975224.

Run:  python train_synth_cls_v2.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import f1_score, confusion_matrix

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
WS = HERE.parent
EX = WS / "data" / "extracted"
sys.path.insert(0, str(HERE))
from featlib_synth import build_features  # noqa: E402
from stream_features import cls_features, MIN_ONSET  # noqa: E402

TAU_ANCHOR = 0.9894
TAU = 0.975224
N_LVL = 12
META_KEYS = ("sid", "idx", "cls", "y0", "ystar", "anchor_kind")


def anchor_from_p1(p1):
    """Deployment anchor rule: first y>=MIN_ONSET with p1>=0.9894, else argmax over y>=MIN_ONSET."""
    p = np.asarray(p1, float)
    n = len(p)
    lo = min(MIN_ONSET, max(0, n - 1))
    seg = p[lo:].copy()
    seg[~np.isfinite(seg)] = -1.0
    hits = np.flatnonzero(seg >= TAU_ANCHOR)
    if hits.size:
        return int(lo + hits[0]), "hit"
    return int(lo + int(np.argmax(seg))), "peak"


def build_matrix(rows):
    names = [k for k in rows[0] if k not in META_KEYS]
    X = np.array([[r[k] for k in names] for r in rows], dtype=float)
    return X, names


def cls_row(d, pitch, cls, y0, sid, idx=None):
    p1 = None
    return None


def main():
    t0 = time.time()
    m_v1 = joblib.load(WS / "synth" / "det_synth_v1_model.joblib")
    m_v1 = m_v1["model"] if isinstance(m_v1, dict) else m_v1
    m_old = joblib.load(WS / "synth" / "cls_synth_big_model.joblib")
    m_old = m_old["model"] if isinstance(m_old, dict) else m_old
    metas = [json.loads(l) for l in open(WS / "synth" / "meta.jsonl", encoding="utf-8")]
    metas.sort(key=lambda m: int(m["idx"]))
    print(f"synth metas {len(metas)}", flush=True)

    syn = []
    for k, m in enumerate(metas, 1):
        idx = int(m["idx"])
        d = np.load(WS / "synth" / "feat" / f"syn_{idx:05d}.npz")
        X1, _ = build_features(d["lr"], d["sharp"], d["trdiff"], d["zstd"], float(m["pitch"]))
        p1 = np.asarray(m_v1.predict_proba(X1)[:, 1], float)
        ystar, kind = anchor_from_p1(p1)
        cls = int(m["cls"])
        if cls == 0:
            syn.append(dict(sid=f"syn_{idx:05d}", idx=idx, cls=0, y0=-1, ystar=ystar, anchor_kind=kind))
            continue
        dd = {"lr": d["lr"], "levels": d["levels"], "sigma": d["sigma"], "sharp": d["sharp"],
              "trdiff": d["trdiff"], "zstd": d["zstd"]}
        f = cls_features(dd, ystar, float(m["pitch"]), ystar)
        syn.append(dict(sid=f"syn_{idx:05d}", idx=idx, cls=cls, y0=int(m["onset"]),
                        ystar=ystar, anchor_kind=kind, **f))
        if k % 400 == 0:
            print(f"  synth features {k}/{len(metas)} ({time.time()-t0:.0f}s)", flush=True)

    tr = [r for r in syn if r["cls"] > 0 and (r["idx"] // 5) % 5 != 4]
    ho = [r for r in syn if r["cls"] > 0 and (r["idx"] // 5) % 5 == 4]
    n_peak_tr = sum(r["anchor_kind"] == "peak" for r in tr)
    n_peak_ho = sum(r["anchor_kind"] == "peak" for r in ho)
    print(f"train degraded {len(tr)} (peak-anchor {n_peak_tr}) | holdout degraded {len(ho)} (peak-anchor {n_peak_ho})",
          flush=True)
    Xtr, names = build_matrix(tr)
    ytr = np.array([r["cls"] for r in tr])
    print("features", len(names), "NaN-free check", int(np.isnan(Xtr).sum()), flush=True)
    clf = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                         min_samples_leaf=12, l2_regularization=1.0, random_state=0)
    clf.fit(Xtr, ytr)
    print("fit done", round(time.time() - t0), "s", flush=True)

    # ---- synthetic holdout (same new anchor rule)
    Xho, _ = build_matrix(ho)
    yho = np.array([r["cls"] for r in ho])
    pred_new = clf.predict(Xho)
    pred_old = m_old.predict(Xho)
    print("\nSYN holdout degraded n=%d" % len(ho))
    print("  new cls+rule accuracy %.4f macroF1 %.4f" % ((pred_new == yho).mean(),
                                                        f1_score(yho, pred_new, average="macro")))
    print("  old cls+rule accuracy %.4f macroF1 %.4f" % ((pred_old == yho).mean(),
                                                        f1_score(yho, pred_old, average="macro")))
    print("  new confusion rows=true cols=pred 1..4:\n", confusion_matrix(yho, pred_new, labels=[1, 2, 3, 4]))

    # ---- real val offline with v5 p_deg and the new anchor rule
    rel = json.load(open(EX / "data" / "release" / "val" / "manifest_val.json", encoding="utf-8"))
    vp = np.load(WS / "synth" / "det_synth_v1_val_preds.npz")
    val_rows = []
    for e in rel:
        sid = e["scan_id"]
        d0 = np.load(WS / "cache" / f"val_{sid}.npz")
        rich = np.load(WS / "cache" / "rich_val" / f"val_{sid}.npz")
        p1 = np.asarray(vp[sid], float)
        ystar, kind = anchor_from_p1(p1)
        dd = {"lr": rich["lr"], "levels": rich["levels"], "sigma": rich["sigma"],
              "sharp": d0["sharp"], "trdiff": d0["trdiff"], "zstd": d0["zstd"]}
        f = cls_features(dd, ystar, float(e["pixel_size_nm"]), ystar)
        val_rows.append(dict(sid=sid, cls=int(e["degradation_class"]), y0=int(e["onset_line"]),
                             ystar=ystar, anchor_kind=kind, **f))
    Xv, _ = build_matrix(val_rows)
    pv_new = clf.predict(Xv)
    pv_old = m_old.predict(Xv)

    # deployed 5-class macro-F1: class 0 if no trigger at TAU else predicted class 1..4
    yt, yp_new, yp_old = [], [], []
    for i, r in enumerate(val_rows):
        sid = r["sid"]
        z = np.load(WS / "runs" / "v5_val" / f"{sid}.npz")
        p_deg = z["p_deg"]
        trig = bool(np.any(p_deg >= TAU))
        yt.append(r["cls"])
        yp_new.append(int(pv_new[i]) if trig else 0)
        yp_old.append(int(pv_old[i]) if trig else 0)
    yt = np.array(yt); yp_new = np.array(yp_new); yp_old = np.array(yp_old)
    print("\nREAL VAL 50 (v5 p_deg, tau=%.6f)" % TAU)
    for nm, yp in (("old cls + old 512/oracle", None), ("old cls + new anchor rule", yp_old),
                   ("new cls + new anchor rule", yp_new)):
        if yp is None:
            # official v5 number for reference
            rep = json.load(open(WS / "runs" / "v5_val" / "score_report.json", encoding="utf-8"))
            print(f"  {nm:28s} macro-F1 {rep['macro_f1']:.4f}  per-class {np.round(rep['f1_by_class'],3)}")
            continue
        print(f"  {nm:28s} macro-F1 {f1_score(yt, yp, average='macro'):.4f}  per-class "
              f"{np.round(f1_score(yt, yp, average=None, labels=[0,1,2,3,4]),3)}")
        print("    confusion true x pred:\n", confusion_matrix(yt, yp, labels=[0,1,2,3,4]))
    n_peak_val = sum(r["anchor_kind"] == "peak" for r in val_rows if r["cls"] > 0)
    print(f"  val degraded peak-anchor {n_peak_val}/40")

    # ---- save
    out_model = WS / "synth" / "cls_synth_big_v2_model.joblib"
    joblib.dump(clf, out_model)
    # keep feature names alongside for provenance
    info = {"anchor_rule": "first y>=103 det-v1 p>=0.9894 else argmax y>=103",
            "tau_anchor": TAU_ANCHOR, "n_features": len(names), "features": names,
            "train_rows": len(tr), "train_peak_anchor": n_peak_tr,
            "holdout_rows": len(ho), "holdout_peak_anchor": n_peak_ho,
            "hyperparams": dict(max_iter=250, learning_rate=0.06, max_leaf_nodes=31,
                                min_samples_leaf=12, l2_regularization=1.0, random_state=0)}
    (WS / "synth" / "cls_synth_big_v2_info.json").write_text(json.dumps(info, indent=1), encoding="utf-8")
    print("\nsaved", out_model, "elapsed", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
