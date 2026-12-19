"""Conditional conformal calibration, and the honest test of it.

The marginal conformal intervals from run_bench.py cover well on average and
badly where the sample moved: on held-out data they hold 77 % inside the 90 %
interval for the tenth of pixels that changed most. Marginal coverage is an
average over easy and hard pixels, so it can look right while the hard pixels
are wrong.

The fix is Mondrian (class-conditional) conformal prediction: split the pixels
into bins by a quantity known *before* the truth arrives, here the predicted
sigma, and calibrate a separate quantile in each bin. A pixel deep inside a gap
next to a cell that is moving lands in a high-sigma bin and gets its own, wider
multiplier.

Development sessions supply both the bin edges and the per-bin quantiles. The
held-out sessions are scored with both schemes so the two can be compared on
the same pixels.

Usage: python -I src/recalibrate.py [--jobs K]
"""
import os
import sys
import csv
import json
import time
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
IMG = os.path.join(ROOT, "data", "Images")
FRACS = [0.25, 0.50, 0.75]
LEVELS = (0.50, 0.80, 0.90, 0.95)
NBIN = 10
SAMPLE = 4000          # pixels kept per cell, to keep the arrays manageable


def gather(args):
    """Predicted sigma, signed error and the move size, on missing pixels."""
    ti, day, p0, p1, p2, seed, coef = args
    rng = np.random.default_rng(seed)
    f0, f1, f2 = C.load_frame(p0), C.load_frame(p1), C.load_frame(p2)
    aa, bb = C.fit_affine(f1, f2, np.ones(f2.shape, bool))
    move = np.abs(f2 - (aa * f1 + bb))
    thr = float(np.quantile(move, 0.90))
    out = []
    for kind in C.MASK_TYPES:
        for frac in FRACS:
            miss = C.make_mask(f2.shape, kind, frac, rng)
            rec, _ = C.recon_kalman_gated3(f2, miss, f1, prev2=f0,
                                           spatial=C.recon_biharmonic)
            X = C.sigma_features(miss, f1, f0, f2)
            sig = C.sigma_predict(X, coef)
            mot = X[..., 2]          # log1p(1e4 * motion between t-2 and t-1)
            idx = np.flatnonzero(miss.ravel())
            take = rng.choice(idx, min(SAMPLE, len(idx)), replace=False)
            out.append(dict(session=day, triplet=ti, mask=kind, frac=frac,
                            sigma=sig.ravel()[take].astype(np.float32),
                            mot=mot.reshape(-1)[take].astype(np.float32),
                            err=(f2 - rec).ravel()[take].astype(np.float32),
                            moved=(move.ravel()[take] > thr)))
    return out


def pmap(fn, items, jobs):
    if jobs <= 1:
        return [fn(i) for i in items]
    import multiprocessing as mp
    with mp.Pool(jobs) as pool:
        return pool.map(fn, items, chunksize=1)


def coverage_rows(recs, fits, split, scheme):
    rows = []
    for d in recs:
        s, e, mv = d["sigma"], d["err"], d["moved"]
        if scheme == "marginal":
            mult = np.array([fits["q_marg"][lv] for lv in LEVELS])[:, None] * s[None, :]
        else:
            key = "sigma" if scheme == "sigma_conditional" else "mot"
            edges, q_bin = fits[key + "_edges"], fits[key + "_q"]
            b = np.clip(np.searchsorted(edges, d[key], side="right") - 1, 0, NBIN - 1)
            mult = np.stack([np.array([q_bin[lv][j] for j in b]) * s
                             for lv in LEVELS])
        pred_hi = d["mot"] >= fits["mot_edges"][-1]   # top predicted-motion bin
        for stratum, sel in (("all", np.ones_like(mv)),
                             ("predicted_high_motion", pred_hi),
                             ("moved", mv)):
            if sel.sum() < 50:
                continue
            rec = dict(split=split, scheme=scheme, stratum=stratum,
                       session=d["session"], triplet=d["triplet"],
                       mask=d["mask"], frac=d["frac"], n=int(sel.sum()),
                       mean_sigma=float(s[sel].mean()),
                       rmse=float(np.sqrt((e[sel] ** 2).mean())))
            for k, lv in enumerate(LEVELS):
                rec[f"cov{int(lv * 100)}"] = float(
                    np.mean(np.abs(e[sel]) <= mult[k][sel]))
            rows.append(rec)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    model = json.load(open(os.path.join(RES, "sigma_model.json")))
    coef = model["coef"]
    seqs = C.index_sequences(IMG)

    t0 = time.time()
    dev = C.triplets(seqs, C.DEV_SESSIONS)
    work = [(ti, d, p0, p1, p2, 4242 + 13 * ti, coef)
            for ti, (d, p0, p1, p2) in enumerate(dev)]
    dev_recs = [r for rr in pmap(gather, work, a.jobs) for r in rr]
    print(f"  dev gathered in {(time.time() - t0) / 60:.1f} min, "
          f"cells={len(dev_recs)}", flush=True)

    # the calibration session supplies the quantiles; the rest are not used here
    cal = [d for d in dev_recs if d["session"] == model["cal_sessions"][0]]
    s = np.concatenate([d["sigma"] for d in cal])
    e = np.concatenate([d["err"] for d in cal])
    mo = np.concatenate([d["mot"] for d in cal])
    ratio = np.abs(e) / np.maximum(s, 1e-9)
    q_marg = {lv: float(np.quantile(ratio, lv)) for lv in LEVELS}
    fits = {"q_marg": q_marg}
    for key, vals in (("sigma", s), ("mot", mo)):
        edges = np.quantile(vals, np.linspace(0, 1, NBIN + 1))[:-1]
        edges[0] = -np.inf
        b = np.clip(np.searchsorted(edges, vals, side="right") - 1, 0, NBIN - 1)
        qb = {}
        for lv in LEVELS:
            qb[lv] = [float(np.quantile(ratio[b == j], lv))
                      if (b == j).sum() > 200 else float(np.quantile(ratio, lv))
                      for j in range(NBIN)]
        fits[key + "_edges"] = edges
        fits[key + "_q"] = qb
    with open(os.path.join(RES, "conformal_bins.json"), "w") as fh:
        json.dump(dict(n_bins=NBIN,
                       sigma_bin_edges=[float(x) for x in fits["sigma_edges"]],
                       motion_bin_edges=[float(x) for x in fits["mot_edges"]],
                       q_marginal={str(k): v for k, v in q_marg.items()},
                       q_per_sigma_bin={str(k): v for k, v in fits["sigma_q"].items()},
                       q_per_motion_bin={str(k): v for k, v in fits["mot_q"].items()},
                       n_calibration_px=int(len(ratio)),
                       n_calibration_frames=len({d["triplet"] for d in cal}),
                       calibration_session=model["cal_sessions"][0]), fh, indent=2)
    print(f"  bins fitted on {len(ratio)} pixels from session "
          f"{model['cal_sessions'][0]}", flush=True)

    held = C.triplets(seqs, C.HELD_SESSIONS)
    hwork = [(ti, d, p0, p1, p2, 909 + 13 * ti, coef)
             for ti, (d, p0, p1, p2) in enumerate(held)]
    held_recs = [r for rr in pmap(gather, hwork, a.jobs) for r in rr]
    rows = []
    SCHEMES = ("marginal", "sigma_conditional", "motion_conditional")
    for scheme in SCHEMES:
        rows += coverage_rows(held_recs, fits, "held", scheme)
    keys = ["split", "scheme", "stratum", "session", "triplet", "mask", "frac",
            "n", "rmse", "mean_sigma", "cov50", "cov80", "cov90", "cov95"]
    with open(os.path.join(RES, "calib2_held.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    print(f"  wrote results/calib2_held.csv rows={len(rows)}", flush=True)

    summ = {}
    for scheme in SCHEMES:
        for stratum in ("all", "predicted_high_motion", "moved"):
            sub = [r for r in rows if r["scheme"] == scheme
                   and r["stratum"] == stratum]
            d = {f"cov{int(lv * 100)}": 100 * float(np.mean(
                [r[f"cov{int(lv * 100)}"] for r in sub])) for lv in LEVELS}
            d["mean_abs_error_pp"] = float(np.mean(
                [abs(d[f"cov{int(lv * 100)}"] - 100 * lv) for lv in LEVELS]))
            d["n_px"] = int(sum(r["n"] for r in sub))
            d["n_cells"] = len(sub)
            summ[f"{scheme}_{stratum}"] = d
    with open(os.path.join(RES, "calib2_summary.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    for k, v in summ.items():
        print(f"  {k:28s} " + " ".join(f"{kk}={vv:.1f}" for kk, vv in v.items()
                                       if kk.startswith("cov")) +
              f"  meanErr={v['mean_abs_error_pp']:.1f}pp  n={v['n_px']}",
              flush=True)


if __name__ == "__main__":
    main()
