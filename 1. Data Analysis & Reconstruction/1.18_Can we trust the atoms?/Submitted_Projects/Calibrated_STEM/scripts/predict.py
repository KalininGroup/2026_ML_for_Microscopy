"""Write official-format prediction CSVs (+ audit extras) for one dataset split.

outputs/predictions/<dataset>-<split>/<method>.csv          image_id,x,y,confidence,image_confidence
outputs/predictions/<dataset>-<split>/<method>.extras.csv   + sigma_px, unsupported flag
outputs/predictions/<dataset>-<split>/<method>.erased.csv   raw-supported columns the method dropped
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import csv  # noqa: E402
import multiprocessing as mp  # noqa: E402
import time  # noqa: E402

import numpy as np  # noqa: E402

from trustatoms import pipeline  # noqa: E402
from trustatoms.data import ROOT, load_split  # noqa: E402

METHODS = None
SCALED = False
ESTIMATOR = "period"


def _init(methods, scaled=False, estimator="period"):
    global METHODS, SCALED, ESTIMATOR
    SCALED = scaled
    ESTIMATOR = estimator
    import torch

    torch.set_num_threads(1)
    METHODS = methods
    pipeline.load_state()


def _one(item):
    row, image, _ = item  # reference coordinates are NOT passed to any method
    out = {}
    for m in METHODS:
        if SCALED and not m.startswith("starter-"):
            from trustatoms.scale import run_scaled

            r = run_scaled(m, image, ESTIMATOR)
        else:
            r = pipeline.run_method(m, image)
        out[m] = {k: r.get(k) for k in ["xy", "confidence", "image_confidence", "sigma", "unsupported", "erased_xy", "expected_f1"]}
    return row["image_id"], out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--methods", default="starter-raw,starter-gaussian,fstar,heatmap,fused")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--scaled", action="store_true", help="post-freeze label-free scale normalisation (transfer data)")
    ap.add_argument("--scale-estimator", default="period", choices=["period", "nn"],
                    help="period = frozen spectral period; nn = POST-HOC nearest-column spacing (scale.column_spacing_peaks)")
    ap.add_argument("--suffix", default="", help="appended to output method names, e.g. -nn")
    args = ap.parse_args()
    methods = args.methods.split(",")
    if not (args.dataset.startswith("ladder") and args.split == "validation"):
        from trustatoms.freeze import check_frozen

        check_frozen()  # held-out data: artefacts must match configs/frozen.json
    data = load_split(args.dataset, args.split)[:: args.stride]
    t0 = time.time()
    with mp.Pool(args.workers, _init, (methods, args.scaled, args.scale_estimator)) as pool:
        res = pool.map(_one, data, chunksize=4)
    out = ROOT / "outputs" / "predictions" / f"{args.dataset}-{args.split}"
    out.mkdir(parents=True, exist_ok=True)
    for m in methods:
        n = f"{m}{args.suffix}"
        with (out / f"{n}.csv").open("w", newline="") as fh, (out / f"{n}.extras.csv").open("w", newline="") as fx, \
                (out / f"{n}.erased.csv").open("w", newline="") as fe:
            w = csv.writer(fh)
            wx = csv.writer(fx)
            we = csv.writer(fe)
            w.writerow(["image_id", "x", "y", "confidence", "image_confidence"])
            wx.writerow(["image_id", "x", "y", "confidence", "image_confidence", "sigma_px", "unsupported", "expected_f1"])
            we.writerow(["image_id", "x", "y"])
            for image_id, o in res:
                r = o[m]
                xy, c, ic = r["xy"], r["confidence"], r["image_confidence"]
                if len(xy) == 0:
                    w.writerow([image_id, "", "", "", f"{ic:.6f}"])
                for i, (x, y) in enumerate(xy):
                    w.writerow([image_id, f"{x:.4f}", f"{y:.4f}", f"{c[i]:.5f}", f"{ic:.6f}"])
                    if r.get("sigma") is not None:
                        wx.writerow([image_id, f"{x:.4f}", f"{y:.4f}", f"{c[i]:.5f}", f"{ic:.6f}",
                                     f"{r['sigma'][i]:.4f}", int(r["unsupported"][i]), f"{r['expected_f1']:.5f}"])
                if r.get("erased_xy") is not None:
                    for x, y in r["erased_xy"]:
                        we.writerow([image_id, f"{x:.4f}", f"{y:.4f}"])
    print(f"{args.dataset}-{args.split}: {len(data)} images x {len(methods)} methods in {time.time()-t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
