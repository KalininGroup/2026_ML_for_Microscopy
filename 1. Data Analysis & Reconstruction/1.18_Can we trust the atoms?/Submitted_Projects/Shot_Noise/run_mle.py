"""Refine detections with the joint Gaussian fit and check error-bar honesty.

For each image: starter detections (Gaussian finder, and raw finder kept at
z > 5), refined on the RAW image. Per matched column we record the position
error before/after refinement and the CRLB sigma, then check coverage of the
95% error circle (radius 2.448 sigma for isotropic 2D Gaussian error).

Writes per-column table and challenge-format predictions for:
  gauss_mle      Gaussian-finder detections, MLE positions
  rawz_mle       raw detections with z > 5, MLE positions
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import match_coordinates

sys.path.insert(0, str(Path(__file__).parent))
from crlb import fit_psf_width  # noqa: E402
from mle import refine  # noqa: E402
from noise_confidence import detection_snr, fit_noise_model  # noqa: E402

Z_CRIT = 5.0
R95 = np.sqrt(-2 * np.log(0.05))  # 2.448


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=1)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    cols, preds = [], []
    rows = read_manifest(args.data, args.split)
    groups = sorted({r["group_id"] for r in rows})[:: args.every]
    for row in [r for r in rows if r["group_id"] in set(groups)]:
        image, truth = read_sample(args.data, row)
        model = fit_noise_model(image)
        variants = {}
        g = predict(image, 1.0)
        zg = detection_snr(image, g["xy"], model)
        variants["gauss_mle"] = (g["xy"], zg)
        r = predict(image, 0.0)
        zr = detection_snr(image, r["xy"], model)
        keep = zr > Z_CRIT
        variants["rawz_mle"] = (r["xy"][keep], zr[keep])
        strong = g["xy"][zg > Z_CRIT]
        s = fit_psf_width(image, strong) if len(strong) >= 3 else 2.2
        conf_img = float((zg > Z_CRIT).mean()) if len(zg) else 0.0
        for name, (xy0, z) in variants.items():
            xy1, A, B, vx, vy = refine(image, xy0, s, model)
            sig = np.sqrt((vx + vy) / 2)
            if name == "rawz_mle":
                conf_img_v = float((zr > Z_CRIT).mean()) if len(zr) else 0.0
            else:
                conf_img_v = conf_img
            if len(xy1) == 0:
                preds.append({"image_id": row["image_id"], "method": name, "x": "", "y": "",
                              "confidence": "", "image_confidence": conf_img_v})
            for k in range(len(xy1)):
                preds.append({"image_id": row["image_id"], "method": name,
                              "x": xy1[k, 0], "y": xy1[k, 1],
                              "confidence": float(1 / (1 + np.exp(-(z[k] - Z_CRIT)))),
                              "image_confidence": conf_img_v})
            pairs0, _ = match_coordinates(xy0, truth)
            for i, j in pairs0:
                e0 = np.hypot(*(xy0[i] - truth[j]))
                e1 = np.hypot(*(xy1[i] - truth[j]))
                cols.append({"image_id": row["image_id"], "noise_level": row["noise_level"],
                             "method": name, "err_before": e0, "err_after": e1,
                             "sigma_crlb": sig[i], "z": z[i], "A": A[i], "s": s})
    pd.DataFrame(cols).to_csv(out / "mle_columns.csv", index=False)
    pd.DataFrame(preds).to_csv(out / "predictions_mle.csv", index=False)
    print(out, len(cols), "matched columns")


if __name__ == "__main__":
    main()
