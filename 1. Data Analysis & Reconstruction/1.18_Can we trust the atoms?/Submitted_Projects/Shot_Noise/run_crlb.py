"""Per-image precision floor (CRLB) vs the starter's achieved position error.

Columns come from the starter's Gaussian detector, kept if matched-filter z > 5
(label-free). The bound at the reference positions is also recorded as a check.

Output: crlb_images.csv with, per image,
  bound_px      mean of truncated-Rayleigh expected error at the CRLB (px)
  bound_truth   same, at the reference positions
  err_raw, err_gaussian   the starter's achieved mean matched error (px)
  eff_raw, eff_gaussian   achieved / bound (<1 means better than physics allows)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample

sys.path.insert(0, str(Path(__file__).parent))
from crlb import column_crlb, column_crlb_correlated, truncated_rayleigh_mean, whiteness_ratio  # noqa: E402
from noise_confidence import detection_snr, fit_noise_model  # noqa: E402

Z_CRIT = 5.0


def bound(image, xy, model):
    c = column_crlb(image, xy, model)
    sig = np.sqrt((c["var_x"] + c["var_y"]) / 2)
    sig = sig[np.isfinite(sig)]
    return float(np.mean(truncated_rayleigh_mean(sig))), float(np.median(sig)), c


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--starter", required=True, help="starter baseline output dir (per_image.csv)")
    p.add_argument("--out", required=True)
    p.add_argument("--every", type=int, default=1, help="use every k-th image")
    args = p.parse_args(argv)
    starter = pd.read_csv(Path(args.starter) / "per_image.csv")
    err = starter.pivot(index="image_id", columns="method", values="mean_error_px")
    rows = []
    rows_all = read_manifest(args.data, args.split)
    groups = set(sorted({r["group_id"] for r in rows_all})[:: args.every])
    for row in [r for r in rows_all if r["group_id"] in groups]:
        image, truth = read_sample(args.data, row)
        model = fit_noise_model(image)
        res = predict(image, 1.0)
        z = detection_snr(image, res["xy"], model)
        xy = res["xy"][z > Z_CRIT]
        if len(xy) < 3:
            continue
        b_det, sig_det, c = bound(image, xy, model)
        b_truth, _, _ = bound(image, truth, model)
        cc = column_crlb_correlated(image, xy, model, c["s"])
        if cc is not None:
            sig_c = np.sqrt((cc["var_x"] + cc["var_y"]) / 2)
            b_corr = float(np.mean(truncated_rayleigh_mean(sig_c[np.isfinite(sig_c)])))
            rho_nn = float((cc["rho"][3, 4] + cc["rho"][4, 3]) / 2)
            noise_scale = cc["scale"]
        else:
            b_corr = rho_nn = noise_scale = np.nan
        rows.append(
            {
                "image_id": row["image_id"],
                "noise_level": row["noise_level"],
                "a": model[0],
                "b": model[1],
                "psf_s": c["s"],
                "median_A": float(np.median(c["A"])),
                "median_B": float(np.median(c["B"])),
                "whiteness": whiteness_ratio(image),
                "sigma_axis_px": sig_det,
                "bound_px": b_det,
                "bound_truth": b_truth,
                "bound_corr": b_corr,
                "rho_nn": rho_nn,
                "noise_scale": noise_scale,
                "err_raw": err.loc[row["image_id"], "raw"],
                "err_gaussian": err.loc[row["image_id"], "gaussian"],
            }
        )
    df = pd.DataFrame(rows)
    df["eff_raw"] = df.err_raw / df.bound_px
    df["eff_gaussian"] = df.err_gaussian / df.bound_px
    df["effc_raw"] = df.err_raw / df.bound_corr
    df["effc_gaussian"] = df.err_gaussian / df.bound_corr
    Path(args.out).mkdir(parents=True, exist_ok=True)
    df.to_csv(Path(args.out) / "crlb_images.csv", index=False)
    print(Path(args.out) / "crlb_images.csv", len(df))


if __name__ == "__main__":
    main()
