# -*- coding: utf-8 -*-
"""Train a per-line degradation detector on synthetic scans; evaluate on real train/val.

Usage: python train_synth_det.py [--max-synth N] [--synth-dir ...]
"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier

sys.stdout.reconfigure(encoding="utf-8")
HERE = Path(__file__).resolve().parent
WS = HERE.parent
EX = WS / "data" / "extracted"
sys.path.insert(0, str(HERE))
from featlib_synth import build_features  # noqa: E402

MIN_ONSET = 103  # spec: onset lines 103..921


def real_scan_series(split, e):
    d = np.load(WS / "cache" / f"{split}_{e['scan_id']}.npz")
    return (d["lr"].astype(float), d["sharp"].astype(float),
            d["trdiff"].astype(float), d["zstd"].astype(float), float(e["pixel_size_nm"]))


def load_real(split, keep_from=MIN_ONSET):
    labels = json.load(open(EX / f"data/release/{split}/manifest_{split}.json", encoding="utf-8"))
    out = []
    for e in labels:
        lr, sharp, trdiff, zstd, px = real_scan_series(split, e)
        X, names = build_features(lr, sharp, trdiff, zstd, px)
        out.append(dict(sid=e["scan_id"], cls=int(e["degradation_class"]),
                        y0=int(e["onset_line"]), X=X, px=px))
    return out, names


def calibrate(peaks, target=0.05):
    peaks = np.sort(np.asarray(peaks, float))[::-1]
    allowed = int(np.floor(target * len(peaks) + 1e-12))
    if allowed >= len(peaks):
        return 1e9
    return float(np.nextafter(peaks[allowed], np.inf))


def evaluate(preds, scans, tau, detail=False):
    clean_peaks = [float(preds[s["sid"]].max()) for s in scans if s["cls"] == 0]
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
            lat.append(1024 - y0); miss += 1; out = "miss"
        elif hits[0] < y0:
            lat.append(1024 - y0); prem += 1; out = "prem"
        else:
            lat.append(int(hits[0]) - y0); valid += 1; out = "valid"
        by.setdefault(s["cls"], []).append((out, lat[-1]))
    res = dict(tau=round(float(tau), 4), far=round(far, 3),
               mean=round(float(np.mean(lat)), 1) if lat else None,
               median=round(float(np.median(lat)), 1) if lat else None,
               valid=valid, prem=prem, miss=miss)
    if detail:
        for c, v in sorted(by.items()):
            res[f"cls{c}"] = dict(mean=round(float(np.mean([x[1] for x in v])), 1),
                                   kinds={k: sum(1 for x in v if x[0] == k) for k in ("valid", "prem", "miss")})
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--synth-dir", default=str(WS / "synth"))
    ap.add_argument("--max-synth", type=int, default=0)
    ap.add_argument("--iters", type=int, default=300)
    ap.add_argument("--leaves", type=int, default=63)
    ap.add_argument("--stride", type=int, default=2, help="subsample lines for training")
    ap.add_argument("--tag", default="v1")
    args = ap.parse_args()

    t0 = time.time()
    sdir = Path(args.synth_dir)
    metas = [json.loads(l) for l in open(sdir / "meta.jsonl", encoding="utf-8") if l.strip()]
    metas = [m for m in metas if (sdir / "feat" / f"syn_{m['idx']:05d}.npz").exists()]
    if args.max_synth:
        metas = metas[: args.max_synth]
    print(f"synthetic scans available: {len(metas)}", flush=True)

    # ---- build synthetic features
    scans = []
    names = None
    for i, m in enumerate(metas):
        d = np.load(sdir / "feat" / f"syn_{m['idx']:05d}.npz")
        X, names = build_features(d["lr"], d["sharp"], d["trdiff"], d["zstd"], m["pitch"])
        scans.append(dict(sid=f"syn_{m['idx']:05d}", cls=int(m["cls"]), y0=int(m["onset"]),
                          X=X, px=float(m["pitch"]), idx=int(m["idx"])))
        if (i + 1) % 200 == 0:
            print(f"  features {i+1}/{len(metas)} ({time.time()-t0:.0f}s)", flush=True)
    # synthetic train / internal holdout split: every 5th scan within each class (~20%)
    syn_tr = [s for s in scans if (s["idx"] // 5) % 5 != 4]
    syn_ho = [s for s in scans if (s["idx"] // 5) % 5 == 4]
    print(f"synth train {len(syn_tr)} holdout {len(syn_ho)}; features={len(names)}", flush=True)

    def stack(sc):
        Xs, ys = [], []
        for s in sc:
            X = s["X"][MIN_ONSET:]
            y = np.zeros(len(X), np.int8)
            if s["cls"] != 0:
                y[max(0, s["y0"] - MIN_ONSET):] = 1
            if args.stride > 1:
                X = X[::args.stride]; y = y[::args.stride]
            Xs.append(X); ys.append(y)
        return np.vstack(Xs), np.concatenate(ys)

    Xtr, ytr = stack(syn_tr)
    print("train matrix", Xtr.shape, "pos frac", round(float(ytr.mean()), 3), flush=True)
    model = HistGradientBoostingClassifier(
        max_iter=args.iters, learning_rate=0.06, max_leaf_nodes=args.leaves,
        min_samples_leaf=200, l2_regularization=1.0, random_state=0, early_stopping=False)
    t1 = time.time(); model.fit(Xtr, ytr); print(f"fit {time.time()-t1:.0f}s", flush=True)

    import joblib
    joblib.dump(model, WS / "synth" / f"det_synth_{args.tag}_model.joblib")

    def predict(sc, mode="proba"):
        if mode == "proba":
            return {s["sid"]: model.predict_proba(s["X"])[:, 1] for s in sc}
        return {s["sid"]: model.decision_function(s["X"]) for s in sc}

    ho_clean = [s["sid"] for s in syn_ho if s["cls"] == 0]
    p_ho = predict(syn_ho)
    tau_syn = calibrate([p_ho[s].max() for s in ho_clean])
    print("SYN holdout proba tau=", round(tau_syn, 4), evaluate(p_ho, syn_ho, tau_syn, detail=True), flush=True)
    d_ho = predict(syn_ho, "dec"); tau_syn_d = calibrate([d_ho[s].max() for s in ho_clean])
    print("SYN holdout dec   tau=", round(tau_syn_d, 4), evaluate(d_ho, syn_ho, tau_syn_d, detail=True), flush=True)

    # ---- real
    val, _ = load_real("val"); train, _ = load_real("train")
    clean_ids = [s["sid"] for s in train if s["cls"] == 0] + [s["sid"] for s in val if s["cls"] == 0]
    results = {"n_synth": len(metas)}
    for mode in ("proba", "dec"):
        ptr = predict(train, mode); pva = predict(val, mode)
        both = {**ptr, **pva}
        tau_real = calibrate([both[s].max() for s in clean_ids])
        rtr = evaluate(ptr, train, tau_real, True); rva = evaluate(pva, val, tau_real, True)
        print(f"REAL[{mode}] tau(40 clean)=", round(tau_real, 4), flush=True)
        print(f"REAL[{mode}] TRAIN:", rtr, flush=True)
        print(f"REAL[{mode}] VAL  :", rva, flush=True)
        results[mode] = {"tau_real": tau_real, "train": rtr, "val": rva}
        if mode == "proba":
            np.savez(WS / "synth" / f"det_synth_{args.tag}_val_preds.npz", **pva)
        else:
            np.savez(WS / "synth" / f"det_synth_{args.tag}_val_dec.npz", **pva)
    results["tau_syn"] = tau_syn
    json.dump(results, open(WS / "synth" / f"det_synth_{args.tag}_metrics.json", "w", encoding="utf-8"),
              indent=1, ensure_ascii=False)
    print("saved", flush=True)


if __name__ == "__main__":
    main()
