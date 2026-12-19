# -*- coding: utf-8 -*-
"""Classifier v3 experiments: anchor policies and training subsets (all validation-driven).

Caches det-v1 p_deg curves for the 2000 synthetic scans, then compares:
  * training subsets: hit-only (y>=103) vs hit-only (old any-y) vs hit+peak (all)
  * deployment anchor: first hit y>=103 else 512 / else det-v1 peak row
Evaluates on synthetic holdout (320 degraded) and real val (50 scans, v5 p_deg tau).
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
META_KEYS = ("sid", "idx", "cls", "y0", "ystar", "anchor_kind")


def anchor_policy(p1, policy):
    p = np.asarray(p1, float)
    n = len(p)
    lo = MIN_ONSET
    if policy == "hit_any":
        ok = np.isfinite(p) & (p >= TAU_ANCHOR)
        h = np.flatnonzero(ok)
        return (int(h[0]), "hit") if h.size else (-1, "none")
    seg = p[lo:].copy()
    seg[~np.isfinite(seg)] = -1.0
    hits = np.flatnonzero(seg >= TAU_ANCHOR)
    if policy == "hit103":
        return (int(lo + hits[0]), "hit") if hits.size else (-1, "none")
    if policy == "peak103":
        if hits.size:
            return int(lo + hits[0]), "hit"
        return int(lo + int(np.argmax(seg))), "peak"
    raise ValueError(policy)


def build_matrix(rows):
    names = [k for k in rows[0] if k not in META_KEYS]
    return np.array([[r[k] for k in names] for r in rows], float), names


def feat_for(d, pitch, ystar):
    dd = {"lr": d["lr"], "levels": d["levels"], "sigma": d["sigma"], "sharp": d["sharp"],
          "trdiff": d["trdiff"], "zstd": d["zstd"]}
    return cls_features(dd, ystar, pitch, ystar)


def load_p1_all(metas, m_v1):
    cache = WS / "synth" / "det_v1_p1_synth.npz"
    if cache.exists():
        z = np.load(cache)
        return {k: z[k] for k in z.files}
    out = {}
    t0 = time.time()
    for k, m in enumerate(metas, 1):
        idx = int(m["idx"])
        d = np.load(WS / "synth" / "feat" / f"syn_{idx:05d}.npz")
        X1, _ = build_features(d["lr"], d["sharp"], d["trdiff"], d["zstd"], float(m["pitch"]))
        p1 = np.asarray(m_v1.predict_proba(X1)[:, 1], np.float32)
        out[f"syn_{idx:05d}"] = p1
        if k % 400 == 0:
            print(f"  p1 {k}/{len(metas)} ({time.time()-t0:.0f}s)", flush=True)
    np.savez_compressed(cache, **out)
    return out


def main():
    t0 = time.time()
    m_v1 = joblib.load(WS / "synth" / "det_synth_v1_model.joblib")
    m_v1 = m_v1["model"] if isinstance(m_v1, dict) else m_v1
    metas = sorted([json.loads(l) for l in open(WS / "synth" / "meta.jsonl", encoding="utf-8")],
                   key=lambda m: int(m["idx"]))
    p1_all = load_p1_all(metas, m_v1)
    print("p1 ready", round(time.time() - t0), "s", flush=True)

    # ---- precompute rows for the three anchor policies
    rows = {"hit_any": [], "hit103": [], "peak103": []}
    for m in metas:
        idx = int(m["idx"])
        sid = f"syn_{idx:05d}"
        cls = int(m["cls"])
        if cls == 0:
            continue
        d = np.load(WS / "synth" / "feat" / f"syn_{idx:05d}.npz")
        pitch = float(m["pitch"])
        for pol in rows:
            ystar, kind = anchor_policy(p1_all[sid], pol)
            if ystar < 0 and pol != "peak103":
                rows[pol].append(dict(sid=sid, idx=idx, cls=cls, y0=int(m["onset"]), ystar=-1, anchor_kind=kind))
            else:
                f = feat_for(d, pitch, ystar)
                rows[pol].append(dict(sid=sid, idx=idx, cls=cls, y0=int(m["onset"]),
                                      ystar=ystar, anchor_kind=kind, **f))
    for pol, rr in rows.items():
        tr = [r for r in rr if (r["idx"] // 5) % 5 != 4]
        ho = [r for r in rr if (r["idx"] // 5) % 5 == 4]
        print(pol, "train degraded", len(tr), "anchor kinds", sum(r["anchor_kind"] == "hit" for r in tr),
              sum(r["anchor_kind"] == "peak" for r in tr), sum(r["anchor_kind"] == "none" for r in tr),
              "| holdout", len(ho), sum(r["anchor_kind"] == "hit" for r in ho),
              sum(r["anchor_kind"] == "peak" for r in ho), sum(r["anchor_kind"] == "none" for r in ho))

    # ---- real val rows for the two deploy policies
    rel = json.load(open(EX / "data" / "release" / "val" / "manifest_val.json", encoding="utf-8"))
    vp = np.load(WS / "synth" / "det_synth_v1_val_preds.npz")
    val_rows = {pol: [] for pol in ("hit103", "peak103")}
    for e in rel:
        sid = e["scan_id"]
        d0 = np.load(WS / "cache" / f"val_{sid}.npz")
        rich = np.load(WS / "cache" / "rich_val" / f"val_{sid}.npz")
        d = {"lr": rich["lr"], "levels": rich["levels"], "sigma": rich["sigma"],
             "sharp": d0["sharp"], "trdiff": d0["trdiff"], "zstd": d0["zstd"]}
        for pol in val_rows:
            ystar, kind = anchor_policy(vp[sid], pol)
            if ystar < 0:
                ystar_use = 512
                kind = "fallback512"
            else:
                ystar_use = ystar
            f = cls_features(d, ystar_use, float(e["pixel_size_nm"]), ystar_use)
            val_rows[pol].append(dict(sid=sid, cls=int(e["degradation_class"]), y0=int(e["onset_line"]),
                                      ystar=ystar_use, anchor_kind=kind, **f))
    for pol in val_rows:
        rr = [r for r in val_rows[pol] if r["cls"] > 0]
        print("VAL", pol, "degraded anchor kinds:",
              sum(r["anchor_kind"] in ("hit",) for r in rr),
              "peak/fallback:", sum(r["anchor_kind"] in ("peak", "fallback512") for r in rr))

    # trigger mask from v5 p_deg
    trig = {}
    for e in rel:
        sid = e["scan_id"]
        z = np.load(WS / "runs" / "v5_val" / f"{sid}.npz")
        trig[sid] = bool(np.any(z["p_deg"] >= TAU))

    def eval_model(name, clf, train_pol):
        # synthetic holdout under peak103 and hit-only subsets
        ho = [r for r in rows["peak103"] if (r["idx"] // 5) % 5 == 4]
        X, _ = build_matrix(ho); y = np.array([r["cls"] for r in ho])
        pr = clf.predict(X)
        hitmask = np.array([r["anchor_kind"] == "hit" for r in ho])
        print(f"\n[{name}] SYN holdout all n={len(ho)} acc {(pr==y).mean():.4f} macroF1 {f1_score(y,pr,average='macro'):.4f} | "
              f"hit-only n={hitmask.sum()} acc {(pr[hitmask]==y[hitmask]).mean():.4f} | "
              f"peak-only n={(~hitmask).sum()} acc {(pr[~hitmask]==y[~hitmask]).mean():.4f}")
        for pol in ("hit103", "peak103"):
            vr = val_rows[pol]
            Xv, _ = build_matrix(vr)
            pv = clf.predict(Xv)
            yt = np.array([r["cls"] for r in vr])
            yp = np.array([int(pv[i]) if (r["cls"] > 0 and trig[r["sid"]]) else 0 for i, r in enumerate(vr)])
            # note: clean scans that trigger keep class 0? No: predicted_class uses argmax when triggered;
            # in v5 a clean false alarm gets a degraded class. For macro-F1 mirror metrics: trigger -> class.
            yp2 = []
            for i, r in enumerate(vr):
                if trig[r["sid"]]:
                    yp2.append(int(pv[i]))
                else:
                    yp2.append(0)
            yp2 = np.array(yp2)
            print(f"  VAL {pol:8s} macroF1 {f1_score(yt, yp2, average='macro'):.4f} per-class "
                  f"{np.round(f1_score(yt, yp2, average=None, labels=[0,1,2,3,4]),3)} conf\n{confusion_matrix(yt, yp2, labels=[0,1,2,3,4])}")

    HP = dict(max_iter=250, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=12,
              l2_regularization=1.0, random_state=0)

    # M1: train hit-only (y>=103)
    tr = [r for r in rows["hit103"] if r["ystar"] >= 0 and (r["idx"] // 5) % 5 != 4]
    X, names = build_matrix(tr); clf1 = HistGradientBoostingClassifier(**HP).fit(X, [r["cls"] for r in tr])
    eval_model("M1 hit103-only", clf1, "hit103")

    # M2: train old style (hit any y)
    tr = [r for r in rows["hit_any"] if r["ystar"] >= 0 and (r["idx"] // 5) % 5 != 4]
    X, names = build_matrix(tr); clf2 = HistGradientBoostingClassifier(**HP).fit(X, [r["cls"] for r in tr])
    eval_model("M2 hit_any (reproduce old)", clf2, "hit_any")

    # M3: train all with peak103, weight hit rows 1.0 and peak rows 0.5
    tr = [r for r in rows["peak103"] if (r["idx"] // 5) % 5 != 4]
    X, names = build_matrix(tr); y = [r["cls"] for r in tr]
    w = np.array([1.0 if r["anchor_kind"] == "hit" else 0.5 for r in tr])
    clf3 = HistGradientBoostingClassifier(**HP).fit(X, y, sample_weight=w)
    eval_model("M3 all, peak weight 0.5", clf3, "peak103")

    # M4: ensemble average of M1 and old model? just report old model too
    m_old = joblib.load(WS / "synth" / "cls_synth_big_model.joblib")
    m_old = m_old["model"] if isinstance(m_old, dict) else m_old
    eval_model("OLD cls model", m_old, "old")

    for nm, clf in (("cls_v3_hit103", clf1), ("cls_v3_hit_any", clf2), ("cls_v3_all_w05", clf3)):
        joblib.dump(clf, WS / "synth" / f"{nm}_model.joblib")
    print("\ntotal", round(time.time() - t0), "s")


if __name__ == "__main__":
    main()
