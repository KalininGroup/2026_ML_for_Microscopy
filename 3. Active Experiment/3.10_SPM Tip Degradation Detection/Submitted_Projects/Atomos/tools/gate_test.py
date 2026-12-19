"""Does switching numbers off outside their sample type help the classifier?
(DEVELOPMENT ONLY: sklearn.) Eryn's recogniser (team.shape_tests.sample_type,
lines 0-96 only) per scan from cache/sample_type.json; gates applied to the cached
fingerprint v3 rows (cache/fp3.npz) by setting the gated numbers to their
'no signal' default. Model: LogReg C=1 (the submitted one) + random forest as a check.
Scores as tools/bakeoff_v3.py (CV train, val at onset+K, official val, official train OOF).

Usage: python tools/gate_test.py
"""
import json, sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import bakeoff_v3 as bk  # noqa: E402
import offline_eval as oe  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

DEFAULTS = {"t5_lopsided": 0.0, "t5c_after": 0.0, "t5c_change": 0.0, "t9_flat": 0.0,
            "t9_band_ratio": 0.05, "t4b_rise": 0.0, "t4b_bias": 0.0,
            "t8_same_change": 0.0, "t8_same_after": 0.5, "t8_aspect_after": 1.0, "t8_holes_ratio": 1.0}


def gate(F, names, types, dens, variant):
    F = F.copy(); idx = {n: i for i, n in enumerate(names)}
    def off(rows, cols):
        for c in cols:
            F[rows, idx[c]] = DEFAULTS[c]
    tall = types == "TALL-ROUND"; thin = types == "THIN"; pores = types == "PORES"
    if variant == "T5c on TALL-ROUND only":
        off(~tall, ["t5c_after", "t5c_change"])
    elif variant == "T5c on TALL-ROUND & >=3 bumps/line":
        off(~(tall & (dens >= 3)), ["t5c_after", "t5c_change"])
    elif variant == "Eryn full scheme":
        off(~tall, ["t5_lopsided", "t5c_after", "t5c_change", "t9_flat", "t9_band_ratio"])
        off(~thin, ["t4b_rise", "t4b_bias"])
        off(~pores, ["t8_same_change", "t8_same_after", "t8_aspect_after", "t8_holes_ratio"])
    elif variant == "full scheme + type one-hot":
        F = gate(F, names, types, dens, "Eryn full scheme")
    if variant.endswith("one-hot"):
        F = np.hstack([F] + [(types == t)[:, None].astype(float) for t in ("TALL-ROUND", "THIN", "PORES")])
    return F


def main():
    d = np.load(ROOT / "cache" / "fp3.npz")
    names = [str(n) for n in d["names"]]; idx = {n: i for i, n in enumerate(names)}
    st = json.load(open(ROOT / "cache" / "sample_type.json"))
    sid, split, cls, kind, fobs = d["scan_id"], d["split"], d["cls"], d["kind"], d["first_obs"]
    types = np.array([st[s][0] for s in sid]); dens = np.array([st[s][1] for s in sid])
    tr = (split == "train") & np.isin(kind, bk.TRAIN_KINDS) & (fobs >= 0)
    va = (split == "val") & np.isin(kind, bk.TRAIN_KINDS)
    v1rows = kind == "v1"
    v1 = oe.load_official(str(ROOT / "runs" / "v1"))
    print(f"{'variant':38s} {'model':14s} {'CV train':>8s} {'val@K':>7s} {'off.val':>8s} {'off.trOOF':>9s}")
    for variant in ("none (submitted)", "T5c on TALL-ROUND only", "T5c on TALL-ROUND & >=3 bumps/line",
                    "Eryn full scheme", "full scheme + type one-hot"):
        F = gate(d["F"], names, types, dens, variant)
        cols = np.arange(F.shape[1])
        for mname in ("LogReg C=1", "Random forest"):
            make = bk.MODELS[mname]
            Xtr, ytr, gtr = F[tr], cls[tr], sid[tr]
            cv = []
            for rep in range(5):
                pred = np.zeros_like(ytr)
                for a_, b_ in StratifiedGroupKFold(5, shuffle=True, random_state=rep).split(Xtr, ytr, gtr):
                    m = make().fit(Xtr[a_], ytr[a_]); pred[b_] = bk.CLASSES[bk.proba(m, Xtr[b_]).argmax(1)]
                cv.append(bk.macro(ytr, pred))
            m = make().fit(Xtr, ytr)
            vk = bk.macro(cls[va], bk.CLASSES[bk.proba(m, F[va]).argmax(1)])
            vv = v1rows & (split == "val")
            ov = bk.official(dict(zip(sid[vv], bk.CLASSES[bk.proba(m, F[vv]).argmax(1)])), v1, "val")
            oof = {}; tv = v1rows & (split == "train")
            for a_, b_ in StratifiedGroupKFold(5, shuffle=True, random_state=0).split(Xtr, ytr, gtr):
                mm = make().fit(Xtr[a_], ytr[a_]); rows = tv & np.isin(sid, list(set(gtr[b_])))
                if rows.any():
                    oof.update(zip(sid[rows], bk.CLASSES[bk.proba(mm, F[rows]).argmax(1)]))
            rest = tv & ~np.isin(sid, list(oof))
            if rest.any():
                oof.update(zip(sid[rest], bk.CLASSES[bk.proba(m, F[rest]).argmax(1)]))
            ot = bk.official(oof, v1, "train")
            print(f"{variant:38s} {mname:14s} {np.mean(cv):8.3f} {vk:7.3f} {ov:8.3f} {ot:9.3f}")


if __name__ == "__main__":
    main()
