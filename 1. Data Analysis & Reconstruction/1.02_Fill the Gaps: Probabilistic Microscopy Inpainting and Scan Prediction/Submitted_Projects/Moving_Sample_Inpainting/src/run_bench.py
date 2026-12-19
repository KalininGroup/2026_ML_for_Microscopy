"""Masked-pixel benchmark over mask types, fractions and methods.

Usage:  python -I src/run_bench.py dev|held [--stride N] [--jobs K]

`dev` uses the five development sessions and also fits the uncertainty model
and the conformal quantiles, writing results/sigma_model.json.
`held` uses the two held-out sessions with every parameter read back from
results/sigma_model.json, and is run once.

The per-triplet work is independent, so `--jobs` spreads it over processes.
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
PROD = "kalman_gated3_bih"   # production method, chosen on development data
LEVELS = (0.50, 0.80, 0.90, 0.95)


def run_methods(prev2, prev, cur, miss, want_gp):
    """Every method on one (frame, mask). Returns name -> reconstruction."""
    out = {}
    out["row_interp"] = C.recon_rowinterp(cur, miss)
    bih = C.recon_biharmonic(cur, miss)
    out["biharmonic"] = bih
    out["prev_affine"] = C.recon_prev_affine(cur, miss, prev)[0]
    s_full = C.recon_spatial_only(cur, miss)
    k_full = C.recon_kalman(cur, miss, prev)[0]
    out["spatial_fill"] = s_full
    out["kalman"] = k_full
    g, info = C.recon_kalman_gated(cur, miss, prev, prev2=prev2,
                                   s_full=s_full, k_full=k_full)
    out["kalman_gated"] = g
    # same filter, but the spatial arm of the blend is biharmonic instead of
    # the fast normalised-convolution filler
    gb, infob = C.recon_kalman_gated(cur, miss, prev, prev2=prev2,
                                     spatial=C.recon_biharmonic,
                                     s_full=bih, k_full=k_full)
    out["kalman_gated_bih"] = gb
    g3, info3 = C.recon_kalman_gated3(cur, miss, prev, prev2=prev2,
                                      spatial=C.recon_biharmonic,
                                      s_full=bih, k_full=k_full)
    out["kalman_gated3_bih"] = g3
    if want_gp:
        gp, _ = C.recon_gp_lines(cur, miss)
        if gp is not None:
            out["gp_rows"] = gp
    return out, info, infob, info3


def one_triplet(args):
    """All masks, fractions and methods for one (prev2, prev, cur)."""
    ti, day, p0, p1, p2, split, seed, want_feats, nseeds = args
    f0, f1, f2 = C.load_frame(p0), C.load_frame(p1), C.load_frame(p2)
    sd = float(f2.std())
    # |cur - affine(prev)| defines the "moved" stratum only; the affine here is
    # fitted on every pixel and is never used by any method.
    aa, bb = C.fit_affine(f1, f2, np.ones(f2.shape, bool))
    move = np.abs(f2 - (aa * f1 + bb))
    moved_thr = float(np.quantile(move, 0.90))
    rows, feats = [], []
    for kind in C.MASK_TYPES:
      for ms in range(nseeds):
        rng = np.random.default_rng(seed + 77 * ms)
        for frac in FRACS:
            miss = C.make_mask(f2.shape, kind, frac, rng)
            recs, info, infob, info3 = run_methods(
                f0, f1, f2, miss,
                want_gp=kind in ("lines_regular", "lines_random"))
            for name, rec in recs.items():
                m = C.metrics(f2, rec, miss)
                rows.append(dict(split=split, session=day, triplet=ti,
                                 mask=kind, frac=frac, mask_seed=ms, method=name,
                                 nrmse=m["rmse"] / sd, gate_w=info["w"],
                                 gate_w_bih=infob["w"],
                                 w_kalman=info3["w_kalman"],
                                 w_prior=info3["w_prior"],
                                 w_spatial=info3["w_spatial"],
                                 achieved_frac=float(miss.mean()), **m))
            if want_feats:
                err = f2 - recs[PROD]
                X = C.sigma_features(miss, f1, f0, f2)
                sel = np.flatnonzero(miss.ravel())
                take = rng.choice(sel, min(1500, len(sel)), replace=False)
                feats.append(dict(
                    X=X.reshape(-1, X.shape[-1])[take].astype(np.float32),
                    e=err.ravel()[take].astype(np.float32),
                    moved=(move.ravel()[take] > moved_thr),
                    session=day, mask=kind, frac=frac))
    return rows, feats


def one_triplet_calib(args):
    """Conformal coverage for one triplet, with the model already frozen."""
    ti, day, p0, p1, p2, split, seed, coef, q = args
    rng = np.random.default_rng(seed)
    f0, f1, f2 = C.load_frame(p0), C.load_frame(p1), C.load_frame(p2)
    aa, bb = C.fit_affine(f1, f2, np.ones(f2.shape, bool))
    move = np.abs(f2 - (aa * f1 + bb))
    moved_thr = float(np.quantile(move, 0.90))
    out = []
    for kind in C.MASK_TYPES:
        for frac in FRACS:
            miss = C.make_mask(f2.shape, kind, frac, rng)
            rec, info = C.recon_kalman_gated3(f2, miss, f1, prev2=f0,
                                              spatial=C.recon_biharmonic)
            sig = C.sigma_predict(C.sigma_features(miss, f1, f0, f2), coef)
            err = (f2 - rec)[miss]
            s = sig[miss]
            mv = move[miss] > moved_thr
            base = dict(split=split, session=day, triplet=ti, mask=kind,
                        frac=frac, n=int(miss.sum()),
                        mean_sigma=float(s.mean()),
                        rmse=float(np.sqrt((err ** 2).mean())))
            extra = dict(
                unc_err_r=float(np.corrcoef(s, np.abs(err))[0, 1])
                if (s.std() > 1e-12 and np.abs(err).std() > 1e-12) else float("nan"),
                cov90_gauss=float(np.mean(np.abs(err) <= 1.645 * s)))
            out.append(dict(stratum="all", **base, **C.coverage(err, s, q), **extra))
            if mv.sum() > 50:
                out.append(dict(stratum="moved",
                                **{**base, "n": int(mv.sum()),
                                   "mean_sigma": float(s[mv].mean()),
                                   "rmse": float(np.sqrt((err[mv] ** 2).mean()))},
                                **C.coverage(err[mv], s[mv], q)))
    return out


def pmap(fn, items, jobs):
    if jobs <= 1:
        return [fn(it) for it in items]
    import multiprocessing as mp
    with mp.Pool(jobs) as pool:
        return pool.map(fn, items, chunksize=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split", choices=["dev", "held"])
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--seeds", type=int, default=1,
                    help="mask realisations per cell; only the four random "
                         "mask types vary with it")
    a = ap.parse_args()

    seqs = C.index_sequences(IMG)
    sessions = C.DEV_SESSIONS if a.split == "dev" else C.HELD_SESSIONS
    trips = C.triplets(seqs, sessions)[::a.stride]
    if a.limit:
        trips = trips[:a.limit]
    print(f"{a.split}: {len(trips)} triplets at 500 s cadence from {sessions}, "
          f"jobs={a.jobs}", flush=True)

    base_seed = 7 if a.split == "dev" else 99
    work = [(ti, d, p0, p1, p2, a.split, base_seed + 1000 * ti,
             a.split == "dev", a.seeds)
            for ti, (d, p0, p1, p2) in enumerate(trips)]
    t0 = time.time()
    res = pmap(one_triplet, work, a.jobs)
    rows = [r for rr, _ in res for r in rr]
    feat_store = [f for _, ff in res for f in ff]
    print(f"  benchmark done in {(time.time() - t0) / 60:.1f} min, "
          f"rows={len(rows)}", flush=True)

    os.makedirs(RES, exist_ok=True)
    keys = ["split", "session", "triplet", "mask", "frac", "mask_seed",
            "achieved_frac",
            "method", "n", "mse", "rmse", "nrmse", "psnr", "ssim", "r",
            "gate_w", "gate_w_bih", "w_kalman", "w_prior", "w_spatial",
            "mae", "max_error", "nrmse_range", "grad_r", "dist_dist"]
    with open(os.path.join(RES, f"bench_{a.split}.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    print(f"  wrote results/bench_{a.split}.csv  rows={len(rows)}", flush=True)

    # ------------------------------------------------- uncertainty (dev only)
    if a.split == "dev":
        rng = np.random.default_rng(3)
        have = sorted({d["session"] for d in feat_store})
        fit_sess = [x for x in have if x != have[-1]] or have
        cal_sess = [have[-1]] if len(have) > 1 else have
        Xf = np.concatenate([d["X"] for d in feat_store if d["session"] in fit_sess])
        ef = np.concatenate([d["e"] for d in feat_store if d["session"] in fit_sess])
        keep = np.abs(ef) > 1e-7
        coef, *_ = np.linalg.lstsq(Xf[keep].astype(np.float64),
                                   np.log(np.abs(ef[keep]).astype(np.float64)),
                                   rcond=None)
        # the log|err| regression estimates the median of |err|; rescale so that
        # the mean of |err| / sigma on the fitting set is 1
        s_fit = C.sigma_predict(Xf[keep], coef)
        coef = coef.copy()
        coef[0] += np.log(float(np.mean(np.abs(ef[keep]) / s_fit)))

        Xc = np.concatenate([d["X"] for d in feat_store if d["session"] in cal_sess])
        ec = np.concatenate([d["e"] for d in feat_store if d["session"] in cal_sess])
        ratio = np.abs(ec) / np.maximum(C.sigma_predict(Xc, coef), 1e-9)
        q = {lv: float(np.quantile(ratio, lv)) for lv in LEVELS}
        model = dict(coef=[float(x) for x in coef],
                     feature_names=["const", "log1p(dist_to_measured)",
                                    "log1p(1e4*motion_proxy)",
                                    "log1p(1e4*local_roughness)"],
                     conformal_q={str(k): v for k, v in q.items()},
                     n_fit_px=int(keep.sum()), n_cal_px=int(len(ratio)),
                     n_fit_frames=len({(d["session"], id(d)) for d in feat_store
                                       if d["session"] in fit_sess}) // len(FRACS),
                     fit_sessions=fit_sess, cal_sessions=cal_sess,
                     inno_sigmas=[1.5, 4, 10, 25, 60])
        with open(os.path.join(RES, "sigma_model.json"), "w") as fh:
            json.dump(model, fh, indent=2)
        print("  wrote results/sigma_model.json", model["conformal_q"], flush=True)
    else:
        model = json.load(open(os.path.join(RES, "sigma_model.json")))

    # ------------------------------------------------- calibration on split
    coef = model["coef"]
    q = {float(k): v for k, v in model["conformal_q"].items()}
    cwork = [(ti, d, p0, p1, p2, a.split, 1234 + 1000 * ti, coef, q)
             for ti, (d, p0, p1, p2) in enumerate(trips)]
    cal_rows = [r for rr in pmap(one_triplet_calib, cwork, a.jobs) for r in rr]
    ckeys = ["split", "stratum", "session", "triplet", "mask", "frac", "n",
             "rmse", "mean_sigma", "cov50", "cov80", "cov90", "cov95",
             "unc_err_r", "cov90_gauss"]
    with open(os.path.join(RES, f"calib_{a.split}.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=ckeys, extrasaction="ignore")
        wr.writeheader()
        for r in cal_rows:
            wr.writerow(r)
    print(f"  wrote results/calib_{a.split}.csv  rows={len(cal_rows)}", flush=True)


if __name__ == "__main__":
    main()
