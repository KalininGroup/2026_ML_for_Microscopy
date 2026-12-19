"""Unseen-data check on the 198 TIFF frames.

They carry no timestamps and share no content with the 391 PNG frames
(verified by hashing), so no temporal method applies. This measures the
spatial half of the pipeline on data from outside the sequences.
"""
import os
import sys
import csv
import glob
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common as C

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
RES = os.path.join(ROOT, "results")
IMG = os.path.join(ROOT, "data", "Images")

def survey():
    """What the TIFF set actually contains, counted."""
    counts = {"2-D 200x300": 0, "2-D 256x256": 0, "3-channel 256x256": 0,
              "other": 0, "flat": 0}
    keep = []
    for f in sorted(glob.glob(os.path.join(IMG, "*.tiff"))):
        a = C.load_frame(f)
        if a.ndim == 2 and a.shape == (200, 300):
            if float(a.std()) < 1e-6:
                counts["flat"] += 1
            else:
                counts["2-D 200x300"] += 1
                keep.append(f)
        elif a.ndim == 2 and a.shape == (256, 256):
            counts["2-D 256x256"] += 1
        elif a.ndim == 3 and a.shape[:2] == (256, 256):
            counts["3-channel 256x256"] += 1
        else:
            counts["other"] += 1
    return keep, counts


def one_file(f):
    a = C.load_frame(f)
    sd = float(a.std())
    rng = np.random.default_rng(abs(hash(os.path.basename(f))) % (2 ** 31))
    rows = []
    for kind in ["lines_regular", "holes", "region"]:
        for frac in [0.25, 0.50, 0.75]:
            miss = C.make_mask(a.shape, kind, frac, rng)
            for name, rec in (("row_interp", C.recon_rowinterp(a, miss)),
                              ("biharmonic", C.recon_biharmonic(a, miss)),
                              ("spatial_fill", C.recon_spatial_only(a, miss))):
                m = C.metrics(a, rec, miss)
                rows.append(dict(file=os.path.basename(f), mask=kind, frac=frac,
                                 method=name, nrmse=m["rmse"] / sd, **m))
    return rows


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", type=int, default=1)
    a = ap.parse_args()
    files, counts = survey()
    print("TIFF set:", counts, flush=True)
    with open(os.path.join(RES, "tiff_survey.json"), "w") as fh:
        json.dump(dict(counts=counts, n_used=len(files)), fh, indent=2)
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.Pool(a.jobs) as pool:
            rows = [r for rr in pool.map(one_file, files, chunksize=1) for r in rr]
    else:
        rows = [r for rr in map(one_file, files) for r in rr]
    keys = ["file", "mask", "frac", "method", "n", "mse", "rmse", "nrmse",
            "psnr", "ssim", "r"]
    with open(os.path.join(RES, "bench_tiff.csv"), "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        wr.writeheader()
        for r in rows:
            wr.writerow(r)
    print(f"wrote results/bench_tiff.csv rows={len(rows)} frames={len(files)}",
          flush=True)

if __name__ == "__main__":
    main()
