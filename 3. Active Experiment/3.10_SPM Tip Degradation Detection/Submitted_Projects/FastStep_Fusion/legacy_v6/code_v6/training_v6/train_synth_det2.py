# -*- coding: utf-8 -*-
"""Detection model v2: featlib_synth (105) + level-derived features (37)."""
import json, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
WS = HERE.parent
EX = WS / "data" / "extracted"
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
    lat = []; valid = prem = miss = 0; by = {}
    for s in scans:
        if s["cls"] == 0: continue
        p = preds[s["sid"]]; hits = np.flatnonzero(p >= tau); y0 = s["y0"]
        if len(hits) == 0: lat.append(1024 - y0); miss += 1; out = "miss"
        elif hits[0] < y0: lat.append(1024 - y0); prem += 1; out = "prem"
        else: lat.append(int(hits[0]) - y0); valid += 1; out = "valid"
        by.setdefault(s["cls"], []).append((out, lat[-1]))
    res = dict(tau=round(float(tau), 4), far=round(far, 3), mean=round(float(np.mean(lat)), 1),
               median=round(float(np.median(lat)), 1), valid=valid, prem=prem, miss=miss)
    if detail:
        for c, v in sorted(by.items()):
            res[f"cls{c}"] = dict(mean=round(float(np.mean([x[1] for x in v])), 1),
                                   kinds={k: sum(1 for x in v if x[0] == k) for k in ("valid", "prem", "miss")})
    return res


def main():
    t0 = time.time()
    metas = [json.loads(l) for l in open(WS / "synth" / "meta.jsonl", encoding="utf-8")]
    scans = []
    names = None
    for m in metas:
        d = np.load(WS / "synth" / "feat" / f"syn_{m['idx']:05d}.npz")
        X, names = all_features(d["lr"], d["sharp"], d["trdiff"], d["zstd"], d["levels"], d["sigma"], m["pitch"])
        scans.append(dict(sid=f"syn_{m['idx']:05d}", cls=int(m["cls"]), y0=int(m["onset"]), X=X, idx=int(m["idx"])))
    tr = [s for s in scans if s["idx"] // 5 % 5 != 4]
    ho = [s for s in scans if s["idx"] // 5 % 5 == 4]
    print(f"scans {len(scans)} features={names and len(names)}; feature build {time.time()-t0:.0f}s", flush=True)

    def stack(sc):
        Xs, ys = [], []
        for s in sc:
            X = s["X"][103::2]; y = np.zeros(len(X), np.int8)
            if s["cls"] != 0: y[max(0, s["y0"] - 103) // 2:] = 1
            Xs.append(X); ys.append(y)
        return np.vstack(Xs), np.concatenate(ys)
    Xtr, ytr = stack(tr)
    model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_leaf_nodes=63,
                                           min_samples_leaf=200, l2_regularization=1.0, random_state=0, early_stopping=False)
    model.fit(Xtr, ytr); print("fit", round(time.time() - t0), "s", flush=True)

    def pred(sc):
        out = {}
        for s in sc:
            p = model.predict_proba(s["X"])[:, 1].copy(); p[:103] = 0.0; out[s["sid"]] = p
        return out
    p_ho = pred(ho)
    tau_syn = calibrate([p_ho[s["sid"]].max() for s in ho if s["cls"] == 0])
    print("SYN holdout:", evaluate(p_ho, ho, tau_syn, True), flush=True)

    # real val (needs rich_val levels/sigma)
    def load_real(split):
        rel = json.load(open(EX / f"data/release/{split}/manifest_{split}.json", encoding="utf-8"))
        out = []
        for e in rel:
            sid = e["scan_id"]; px = float(e["pixel_size_nm"])
            d0 = np.load(WS / "cache" / f"{split}_{sid}.npz")
            rich_dir = "rich_val" if split == "val" else "rich_train"
            rp = WS / "cache" / rich_dir / f"{split}_{sid}.npz"
            if not rp.exists(): continue
            rich = np.load(rp)
            X, _ = all_features(rich["lr"], d0["sharp"], d0["trdiff"], d0["zstd"], rich["levels"], rich["sigma"], px)
            out.append(dict(sid=sid, cls=int(e["degradation_class"]), y0=int(e["onset_line"]), X=X))
        return out
    val = load_real("val"); train = load_real("train")
    print("real train loaded", len(train), "val loaded", len(val), flush=True)
    # clean calibration set: 40 clean scans = all clean in train+val
    ptr, pva = pred(train), pred(val)
    clean_ids = [s["sid"] for s in train if s["cls"] == 0] + [s["sid"] for s in val if s["cls"] == 0]
    both = {**ptr, **pva}
    tau = calibrate([both[s].max() for s in clean_ids])
    print("REAL tau(40 clean) =", round(tau, 6), flush=True)
    print("REAL VAL  :", evaluate(pva, val, tau, True), flush=True)
    if len(train):
        print("REAL TRAIN:", evaluate(ptr, train, tau, True), flush=True)
    import joblib
    joblib.dump({"model": model, "names": names}, WS / "synth" / "det_synth_v2_model.joblib")
    json.dump({"n_features": len(names), "tau": tau, "val": evaluate(pva, val, tau, True),
               "train": evaluate(ptr, train, tau, True) if len(train) else None,
               "syn_ho": evaluate(p_ho, ho, tau_syn, True)},
              open(WS / "synth" / "det_synth_v2_metrics.json", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("done", round(time.time() - t0), "s", flush=True)


if __name__ == "__main__":
    main()
