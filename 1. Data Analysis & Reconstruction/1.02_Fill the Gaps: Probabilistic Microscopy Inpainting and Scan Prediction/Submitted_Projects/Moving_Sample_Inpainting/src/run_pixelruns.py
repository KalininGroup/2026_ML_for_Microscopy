"""The challenge's seventh damage type: runs of missing pixels along a line.

The method, its gate and the uncertainty model were all frozen before this
script was written, so this is a held-out evaluation of a mask type the main
benchmark does not contain, not a new fit.

Usage: python -I src/run_pixelruns.py [--jobs K]
"""
import os
import sys
import csv
import json
import argparse
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES, IMG = os.path.join(ROOT, "results"), os.path.join(ROOT, "data", "Images")
FRACS = [0.25, 0.50, 0.75]
LEVELS = (0.50, 0.80, 0.90, 0.95)


def one(args):
    ti, day, p0, p1, p2, seed, coef, q = args
    f0, f1, f2 = C.load_frame(p0), C.load_frame(p1), C.load_frame(p2)
    sd = float(f2.std())
    rows = []
    for ms in range(3):
        rng = np.random.default_rng(seed + 31 * ms)
        for frac in FRACS:
            miss = C.make_mask(f2.shape, "pixel_runs", frac, rng)
            recs = {
                "row_interp": C.recon_rowinterp(f2, miss),
                "biharmonic": C.recon_biharmonic(f2, miss),
                "prev_affine": C.recon_prev_affine(f2, miss, f1)[0],
            }
            recs["kalman_gated3_bih"] = C.recon_kalman_gated3(
                f2, miss, f1, prev2=f0, spatial=C.recon_biharmonic)[0]
            sig = C.sigma_predict(C.sigma_features(miss, f1, f0, f2), coef)
            for name, rec in recs.items():
                m = C.metrics(f2, rec, miss)
                r = dict(session=day, triplet=ti, mask_seed=ms, frac=frac,
                         achieved_frac=float(miss.mean()), method=name,
                         nrmse=m["rmse"] / sd, **m)
                if name == "kalman_gated3_bih":
                    err = (f2 - rec)[miss]
                    r.update(C.coverage(err, sig[miss], q))
                rows.append(r)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    model = json.load(open(os.path.join(RES, "sigma_model.json")))
    coef = model["coef"]
    q = {float(k): v for k, v in model["conformal_q"].items()}
    seqs = C.index_sequences(IMG)
    trips = C.triplets(seqs, C.HELD_SESSIONS)
    work = [(ti, d, p0, p1, p2, 606 + 17 * ti, coef, q)
            for ti, (d, p0, p1, p2) in enumerate(trips)]
    print(f"pixel runs on {len(work)} held-out triplets x 3 mask draws",
          flush=True)
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.Pool(a.jobs) as pool:
            rows = [r for rr in pool.map(one, work, chunksize=1) for r in rr]
    else:
        rows = [r for rr in map(one, work) for r in rr]
    keys = ["session", "triplet", "mask_seed", "frac", "achieved_frac", "method",
            "n", "mse", "rmse", "nrmse", "psnr", "ssim", "r", "mae", "max_error",
            "nrmse_range", "grad_r", "dist_dist", "cov50", "cov80", "cov90", "cov95"]
    with open(os.path.join(RES, "bench_pixelruns_held.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    summ = {}
    for frac in FRACS:
        for me in sorted({r["method"] for r in rows}):
            sub = [r for r in rows if r["frac"] == frac and r["method"] == me]
            d = dict(n_frames=len(sub),
                     n_missing_px=int(sum(r["n"] for r in sub)),
                     nrmse=float(np.mean([r["nrmse"] for r in sub])),
                     psnr=float(np.mean([r["psnr"] for r in sub])),
                     ssim=float(np.mean([r["ssim"] for r in sub])))
            if me == "kalman_gated3_bih":
                for lv in LEVELS:
                    d[f"cov{int(lv * 100)}"] = 100 * float(np.mean(
                        [r[f"cov{int(lv * 100)}"] for r in sub]))
            summ[f"{me}@{frac}"] = d
    with open(os.path.join(RES, "table_pixelruns_held.json"), "w") as fh:
        json.dump(summ, fh, indent=2)
    for frac in FRACS:
        line = f"  {int(frac * 100)} % missing: "
        line += "  ".join(f"{me.split('@')[0]}={summ[f'{me}']['nrmse']:.4f}"
                          for me in sorted(summ) if me.endswith(f"@{frac}"))
        print(line, flush=True)


if __name__ == "__main__":
    main()
