"""Run the trust layer on one image of your own.

    python assess.py my_image.npy            # or .tif / .png (single channel)
    python assess.py my_image.npy --out atoms.csv

Prints a short report and writes one row per supported atom:
x, y (px), z (support in sigma), r95 (95% error radius, px).

What it assumes, so you can judge whether it applies to your data:
  * the image is in detector counts or proportional to them (shot noise, var = a*mean + b);
  * columns look roughly like 2D Gaussians of one width;
  * noise is close to white. Scan-correlated noise makes single-image error bars too
    small (see twin_study.py); then use repeat frames instead.
The accept threshold and the error-bar scale were calibrated on the challenge's
synthetic validation scenes. On other data treat the verdict as a guide, not a guarantee.
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from atoms_challenge.baseline import predict  # noqa: E402
from crlb import fit_psf_width  # noqa: E402
from mle import refine  # noqa: E402
from noise_confidence import detection_snr, fit_noise_model  # noqa: E402

TAU_RAW_5PCT = 0.8714   # out/accept_rule.csv, raw finder, 5% target
CAL = {"sigma_sys": 0.2272, "q95": 3.176}   # out/mle-ladder500-test/errorbar_calibration.json, rawz_mle


def assess(image, z_min=5.0):
    """Return a dict with the supported atoms, their error radii and the image verdict."""
    image = np.asarray(image, float)
    model = fit_noise_model(image)
    raw = predict(image, 0.0)
    if not len(raw["xy"]):
        return {"n_detected": 0, "n_supported": 0, "confidence": 0.0, "accept": False,
                "xy": np.zeros((0, 2)), "z": np.zeros(0), "r95": np.zeros(0), "noise_model": model}
    z = detection_snr(image, raw["xy"], model)
    keep = z > z_min
    xy, r95 = np.zeros((0, 2)), np.zeros(0)
    if keep.any():
        s = fit_psf_width(image, raw["xy"][keep])
        xy, _, _, vx, vy = refine(image, raw["xy"][keep], s, model)
        r95 = CAL["q95"] * np.sqrt((vx + vy) / 2 + CAL["sigma_sys"] ** 2)
    conf = float(keep.mean())
    return {"n_detected": int(len(z)), "n_supported": int(keep.sum()), "confidence": conf,
            "accept": conf >= TAU_RAW_5PCT, "xy": xy, "z": z[keep], "r95": r95,
            "starter_confidence": float(raw["image_confidence"]), "noise_model": model}


def load(path):
    p = Path(path)
    if p.suffix == ".npy":
        return np.load(p)
    from PIL import Image
    return np.asarray(Image.open(p), dtype=float)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("image")
    ap.add_argument("--out", help="CSV of supported atoms")
    a = ap.parse_args()
    img = load(a.image)
    if img.ndim == 3:
        img = img.mean(-1)
    r = assess(img)
    print(f"{r['n_detected']} peaks found, {r['n_supported']} supported at 5 sigma "
          f"(image confidence {r['confidence']:.2f}; the starter alone would say "
          f"{r.get('starter_confidence', 0):.2f}).")
    if len(r["r95"]):
        print(f"95% error radius: median {np.median(r['r95']):.2f} px, worst {r['r95'].max():.2f} px.")
    print("Verdict:", "accept (certified <= 5% failure on the calibration data)" if r["accept"]
          else "do not trust this image as is; collect more dose or frames")
    a_, b_ = r["noise_model"]
    print(f"Noise model: var = {a_:.4g} * mean + {b_:.4g}"
          + (f"  (about {1 / a_:.3g} counts per unit intensity)" if a_ > 0 else ""))
    if a.out:
        np.savetxt(a.out, np.column_stack([r["xy"], r["z"], r["r95"]]), delimiter=",",
                   header="x,y,z,r95", comments="", fmt="%.3f")
        print("wrote", a.out)


if __name__ == "__main__":
    main()
