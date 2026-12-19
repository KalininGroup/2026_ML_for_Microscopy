"""Audit image enhancers with the trust layer.

Same fixed finder (starter local-max + centroid, sigma=0) on each enhanced
image. For every detection the trust layer asks, using the RAW data only:
  - support: matched-filter z on the raw image (z <= 5 -> not supported)
  - shift:   distance between the enhanced-image position and the joint
             Gaussian fit on the raw image, in units of the CRLB sigma
Writes per-detection table and challenge-format predictions per enhancer.
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter

from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import match_coordinates

sys.path.insert(0, str(Path(__file__).parent))
from crlb import fit_psf_width  # noqa: E402
from mle import refine  # noqa: E402
from noise_confidence import detection_snr, fit_noise_model  # noqa: E402

Z_CRIT = 5.0


def anscombe(image, a, b):
    """Generalised Anscombe: Poisson-Gaussian (gain a, var b) -> unit variance."""
    if a <= 1e-12:
        return image / np.sqrt(max(b, 1e-12)), lambda y: y * np.sqrt(max(b, 1e-12))
    counts = image / a
    rn = b / a**2  # read-noise variance in count units
    f = 2 * np.sqrt(np.maximum(counts + 3 / 8 + rn, 0))
    return f, lambda y: a * ((y / 2) ** 2 - 3 / 8 - rn)


def enhancers(image, model):
    a, b = model
    out = {"raw": image, "gaussian": gaussian_filter(image, 1.0)}
    f, inv = anscombe(image, a, b)
    from skimage.restoration import denoise_nl_means, denoise_tv_chambolle
    import bm3d

    out["nlm"] = inv(denoise_nl_means(f, h=0.8, sigma=1.0, patch_size=5, patch_distance=6, fast_mode=True))
    out["tv"] = inv(denoise_tv_chambolle(f, weight=0.6))
    out["bm3d"] = inv(np.asarray(bm3d.bm3d(f, sigma_psd=1.0)))
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    det, preds, timing = [], [], {}
    for row in read_manifest(args.data, args.split):
        image, truth = read_sample(args.data, row)
        model = fit_noise_model(image)
        enh = enhancers(image, model)
        for name, im in enh.items():
            t0 = time.perf_counter()
            res = predict(im, 0.0)
            timing[name] = timing.get(name, 0) + time.perf_counter() - t0
            xy = res["xy"]
            z = detection_snr(image, xy, model)  # support in RAW data
            strong = xy[z > Z_CRIT]
            s = fit_psf_width(image, strong) if len(strong) >= 3 else 2.2
            xy_fit, A, B, vx, vy = refine(image, xy, s, model)
            sig = np.sqrt((vx + vy) / 2)
            shift = np.hypot(*(xy - xy_fit).T) if len(xy) else np.empty(0)
            pairs, _ = match_coordinates(xy, truth)
            tp = np.zeros(len(xy), bool)
            err = np.full(len(xy), np.nan)
            if len(pairs):
                tp[pairs[:, 0]] = True
                err[pairs[:, 0]] = np.hypot(*(xy[pairs[:, 0]] - truth[pairs[:, 1]]).T)
            conf_img = float((z > Z_CRIT).mean()) if len(z) else 0.0
            for k in range(len(xy)):
                det.append({"image_id": row["image_id"], "noise_level": row["noise_level"],
                            "enhancer": name, "z_raw": z[k], "shift_px": shift[k],
                            "sigma_crlb": sig[k], "is_tp": tp[k], "err_px": err[k]})
            for variant, keep in [(name, np.ones(len(xy), bool)), (name + "_z", z > Z_CRIT)]:
                kept = xy[keep]
                if not len(kept):
                    preds.append({"image_id": row["image_id"], "method": variant, "x": "", "y": "",
                                  "confidence": "", "image_confidence": conf_img})
                for (x, y), zz in zip(kept, z[keep]):
                    preds.append({"image_id": row["image_id"], "method": variant, "x": x, "y": y,
                                  "confidence": float(1 / (1 + np.exp(-(zz - Z_CRIT)))),
                                  "image_confidence": conf_img})
    pd.DataFrame(det).to_csv(out / "audit_detections.csv", index=False)
    pd.DataFrame(preds).to_csv(out / "predictions_audit.csv", index=False)
    print(out, len(det), "detections")


if __name__ == "__main__":
    main()
