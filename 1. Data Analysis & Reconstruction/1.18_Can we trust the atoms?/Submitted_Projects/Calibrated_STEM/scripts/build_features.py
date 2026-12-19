"""Build candidate-column trust tables for a dataset split and an enhancer.

Output: outputs/features/<dataset>__<split>__<enhancer>.npz with per-candidate features,
positions, detector membership and (for scoring only) a one-to-one match label.
Labels are never used to build features; they are stored for calibration (validation) and
for scoring (test / experimental).
"""

import os

for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json
import multiprocessing as mp
import time
from pathlib import Path

import numpy as np

from trustatoms.data import ROOT, load_split, match_coordinates
from trustatoms.denoisers import ENHANCERS
from trustatoms.finder import FinderParams
from trustatoms.trust import COLUMN_FEATURES, column_table, heatmap_peaks

PARAMS = None
ENH = None
UNET = {}


def get_enhancer(name):
    if name in ENHANCERS:
        return ENHANCERS[name]
    if name.startswith("unet"):
        from trustatoms.unet import Predictor

        if name not in UNET:
            if name == "unet_heatmap":
                from trustatoms.unet import Ensemble

                UNET[name] = Ensemble(sorted((ROOT / "checkpoints").glob("unet_heatmap_s*.pt")), device="cpu")
            else:
                UNET[name] = Predictor(ROOT / "checkpoints" / "unet_denoise_s0.pt", device="cpu")
        return UNET[name]
    raise KeyError(name)


def _init(params, enh):
    global PARAMS, ENH
    import torch

    torch.set_num_threads(1)
    PARAMS = FinderParams(**params)
    ENH = enh


def _one(args):
    row, image, ref = args
    f = get_enhancer(ENH)
    if ENH == "unet_heatmap":
        heat, heat_std = f(image)
        pts, sc = heatmap_peaks(heat)
        t = column_table(image, None, PARAMS, enh_points=pts, enh_scores=sc, heat=heat, heat_std=heat_std)
    else:
        enhanced = None if ENH == "raw" else f(image)
        t = column_table(image, enhanced, PARAMS)
    xy = t["xy"]
    label = np.zeros(len(xy), bool)
    if len(xy) and len(ref):
        pairs, _ = match_coordinates(xy, ref, 2.0)
        label[pairs[:, 0]] = True
    # position error of each matched candidate (for uncertainty calibration)
    err = np.full(len(xy), np.nan)
    dvec = np.full((len(xy), 2), np.nan)
    if len(xy) and len(ref):
        pairs, d = match_coordinates(xy, ref, 2.0)
        err[pairs[:, 0]] = d
        dvec[pairs[:, 0]] = xy[pairs[:, 0]] - ref[pairs[:, 1]]
    return {
        "image_id": row["image_id"], "group_id": row["group_id"], "noise_level": row["noise_level"],
        "xy": xy, "features": t["features"], "member": t["member"], "label": label, "err": err,
        "dvec": dvec, "n_ref": len(ref), "spacing": t["spacing"], "width": t["evidence"]["width"],
        "crlb": t["evidence"]["crlb"],
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--split", default=None)
    ap.add_argument("--enhancer", default="raw")
    ap.add_argument("--params", default=str(ROOT / "configs" / "finder_tuned.json"))
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--stride", type=int, default=1)
    args = ap.parse_args()
    params = json.loads(Path(args.params).read_text())["params"]
    data = load_split(args.dataset, args.split)[:: args.stride]
    t0 = time.time()
    workers = args.workers if not args.enhancer.startswith("unet") else min(args.workers, 6)
    with mp.Pool(workers, _init, (params, args.enhancer)) as pool:
        res = pool.map(_one, data, chunksize=4)
    out = ROOT / "outputs" / "features"
    out.mkdir(parents=True, exist_ok=True)
    n = np.array([len(r["xy"]) for r in res])
    cat = lambda k: np.concatenate([r[k] for r in res]) if n.sum() else np.empty(0)
    np.savez_compressed(
        out / f"{args.dataset}__{args.split or 'all'}__{args.enhancer}.npz",
        image_id=np.array([r["image_id"] for r in res]),
        group_id=np.array([r["group_id"] for r in res]),
        noise_level=np.array([r["noise_level"] for r in res]),
        n_cand=n, n_ref=np.array([r["n_ref"] for r in res]),
        spacing=np.array([r["spacing"] for r in res]), width=np.array([r["width"] for r in res]),
        xy=cat("xy").reshape(-1, 2), features=cat("features").reshape(-1, len(COLUMN_FEATURES)),
        member=cat("member").reshape(-1, 3), label=cat("label"), err=cat("err"),
        dvec=cat("dvec").reshape(-1, 2), crlb=cat("crlb"), feature_names=np.array(COLUMN_FEATURES),
        params=json.dumps(params),
    )
    print(f"{args.dataset} {args.split} {args.enhancer}: {len(res)} images, {n.sum()} candidates, {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
