"""Give the GP baseline its best shot.

The GP over scan lines is the strongest classical competitor for line masks,
so leaving its kernel at a guessed length scale would make the comparison
unfair. This grids the length scale and the noise on development triplets
only, writes every cell to results/gp_tuning.csv, and stores the winner in
results/gp_params.json, which common.recon_gp_lines then reads.

Usage: python -I src/tune_gp.py [--jobs K] [--stride N]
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
RES = os.path.join(ROOT, "results")
IMG = os.path.join(ROOT, "data", "Images")
LENGTHS = [1.0, 1.5, 2.0, 3.0, 5.0, 8.0, 12.0, 20.0]
NOISES = [1e-4, 1e-3, 1e-2, 1e-1]
FRACS = [0.25, 0.50, 0.75]
MASKS = ["lines_regular", "lines_random"]


def one(args):
    ti, p2, seed = args
    rng = np.random.default_rng(seed)
    f2 = C.load_frame(p2)
    sd = float(f2.std())
    out = []
    for kind in MASKS:
        for frac in FRACS:
            miss = C.make_mask(f2.shape, kind, frac, rng)
            for L in LENGTHS:
                for nz in NOISES:
                    rec, _ = C.recon_gp_lines(f2, miss, length=L, noise=nz)
                    if rec is None:
                        continue
                    m = C.metrics(f2, rec, miss)
                    out.append(dict(triplet=ti, mask=kind, frac=frac, length=L,
                                    noise=nz, nrmse=m["rmse"] / sd, ssim=m["ssim"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()
    seqs = C.index_sequences(IMG)
    trips = C.triplets(seqs, C.DEV_SESSIONS)[::a.stride]
    work = [(ti, t[3], 500 + ti) for ti, t in enumerate(trips)]
    print(f"tuning the GP on {len(work)} development frames, "
          f"{len(LENGTHS)}x{len(NOISES)} grid", flush=True)
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.Pool(a.jobs) as pool:
            rows = [r for rr in pool.map(one, work, chunksize=1) for r in rr]
    else:
        rows = [r for rr in map(one, work) for r in rr]
    with open(os.path.join(RES, "gp_tuning.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["triplet", "mask", "frac", "length",
                                            "noise", "nrmse", "ssim"])
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    agg = {}
    for r in rows:
        agg.setdefault((r["length"], r["noise"]), []).append(r["nrmse"])
    best = min(agg, key=lambda k: float(np.mean(agg[k])))
    params = dict(length=best[0], noise=best[1],
                  mean_nrmse=float(np.mean(agg[best])),
                  n_frames=len(work), n_cells=len(agg[best]),
                  grid_lengths=LENGTHS, grid_noises=NOISES,
                  tuned_on="development sessions only, line masks only")
    with open(os.path.join(RES, "gp_params.json"), "w") as fh:
        json.dump(params, fh, indent=2)
    ranked = sorted(agg, key=lambda k: float(np.mean(agg[k])))[:5]
    for k in ranked:
        print(f"  length {k[0]:5.1f} noise {k[1]:.0e}  nrmse {np.mean(agg[k]):.4f}",
              flush=True)
    print("  chose", params["length"], params["noise"], flush=True)


if __name__ == "__main__":
    main()
