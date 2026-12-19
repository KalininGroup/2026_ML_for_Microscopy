# -*- coding: utf-8 -*-
"""Fallback-anchor study for the anchor-consistent classifier (M1 = cls trained on hit>=103).

Evaluates M1 on real val (50) and real train (150) with several fallback anchors for
scans whose det-v1 p_deg never reaches 0.9894 after line 103:
  512, det1-peak, ensemble-trigger, ensemble-peak
Also reports how the old (hit_any) training anchors differ from hit>=103.
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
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


def first_hit(p, lo=MIN_ONSET):
    seg = np.asarray(p, float)[lo:]
    h = np.flatnonzero(np.isfinite(seg) & (seg >= TAU_ANCHOR))
    return int(lo + h[0]) if h.size else -1


def build_matrix(rows):
    names = [k for k in rows[0] if k not in META_KEYS]
    return np.array([[r[k] for k in names] for r in rows], float), names


def main():
    clf = joblib.load(WS / "synth" / "cls_v3_hit103_model.joblib")
    m_v1 = joblib.load(WS / "synth" / "det_synth_v1_model.joblib")
    m_v1 = m_v1["model"] if isinstance(m_v1, dict) else m_v1

    # --- how do hit_any and hit103 anchors differ on synthetic training rows?
    p1s = np.load(WS / "synth" / "det_v1_p1_synth.npz")
    metas = sorted([json.loads(l) for l in open(WS / "synth" / "meta.jsonl", encoding="utf-8")],
                   key=lambda m: int(m["idx"]))
    diff = 0; early = 0; n_hit = 0
    for m in metas:
        if int(m["cls"]) == 0 or (int(m["idx"]) // 5) % 5 == 4:
            continue
        p = p1s[f"syn_{int(m['idx']):05d}"]
        any_h = np.flatnonzero(np.isfinite(p) & (p >= TAU_ANCHOR))
        y_any = int(any_h[0]) if any_h.size else -1
        y_103 = first_hit(p)
        if y_any >= 0 and y_any < MIN_ONSET:
            early += 1
        if y_any != y_103:
            diff += 1
        if y_103 >= 0:
            n_hit += 1
    print(f"synth train degraded rows: hits>=103 {n_hit}; early (<103) hits {early}; ystar differs {diff}")

    for split in ("val", "train"):
        rel = json.load(open(EX / f"data/release/{split}/manifest_{split}.json", encoding="utf-8"))
        # p_deg ensemble curves from det_ens_data (zeroed <103, matches v5 p_deg)
        ens = np.load(WS / "synth" / "det_ens_data.npz")
        rows = []
        for e in rel:
            sid = e["scan_id"]
            d0 = np.load(WS / "cache" / f"{split}_{sid}.npz")
            rich = np.load(WS / "cache" / f"rich_{split}" / f"{split}_{sid}.npz")
            X1, _ = build_features(d0["lr"], d0["sharp"], d0["trdiff"], d0["zstd"], float(e["pixel_size_nm"]))
            p1 = np.asarray(m_v1.predict_proba(X1)[:, 1], float)
            p_ens = np.maximum(ens[f"{split}__{sid}__p2"], ens[f"{split}__{sid}__p3"]).astype(float)
            rows.append(dict(e=e, sid=sid, p1=p1, p_ens=p_ens, rich=rich, d0=d0))
        print(f"\n===== {split.upper()} n={len(rows)}")
        # per-scan trigger at TAU
        for r in rows:
            r["trig"] = bool(np.any(r["p_ens"] >= TAU))

        def eval_policy(pol):
            fdicts = []
            for r in rows:
                y = first_hit(r["p1"])
                if y < 0:
                    seg1 = r["p1"][MIN_ONSET:].copy(); seg1[~np.isfinite(seg1)] = -1
                    sege = r["p_ens"][MIN_ONSET:].copy()
                    if pol == "512":
                        y = 512
                    elif pol == "p1_peak":
                        y = MIN_ONSET + int(np.argmax(seg1))
                    elif pol == "ens_trig":
                        h = np.flatnonzero(sege >= TAU)
                        y = (MIN_ONSET + int(h[0])) if h.size else (MIN_ONSET + int(np.argmax(seg1)))
                    elif pol == "ens_peak":
                        y = MIN_ONSET + int(np.argmax(sege))
                    else:
                        raise ValueError(pol)
                d = {"lr": r["rich"]["lr"], "levels": r["rich"]["levels"], "sigma": r["rich"]["sigma"],
                     "sharp": r["d0"]["sharp"], "trdiff": r["d0"]["trdiff"], "zstd": r["d0"]["zstd"]}
                fdicts.append(cls_features(d, y, float(r["e"]["pixel_size_nm"]), y))
            names = list(fdicts[0].keys())
            X = np.array([[fd[k] for k in names] for fd in fdicts], float)
            pr = clf.predict(X)
            yt = np.array([int(r["e"]["degradation_class"]) for r in rows])
            yp = np.array([int(pr[i]) if r["trig"] else 0 for i, r in enumerate(rows)])
            f1 = f1_score(yt, yp, average="macro")
            return f1, f1_score(yt, yp, average=None, labels=[0, 1, 2, 3, 4]), confusion_matrix(yt, yp, labels=[0, 1, 2, 3, 4])

        for pol in ("512", "p1_peak", "ens_trig", "ens_peak"):
            f1, per, cm = eval_policy(pol)
            print(f"  policy {pol:9s} macroF1 {f1:.4f} per-class {np.round(per,3)}")
            if pol in ("512", "p1_peak"):
                print("   ", cm.tolist())


if __name__ == "__main__":
    main()
