"""Run the unchanged starter detector, then compute noise-aware features.

Writes, per split:
  features_images.csv      one row per (image, method)
  features_detections.csv  one row per detection, with TP/FP label (for
                           evaluation only; labels never enter a score)
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from atoms_challenge.baseline import predict
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, match_coordinates

sys.path.insert(0, str(Path(__file__).parent))
from noise_confidence import image_features  # noqa: E402


def quantization_a(image):
    """1/dose from the spacing of discrete values (synthetic Poisson only)."""
    v = np.unique(image)
    if len(v) > 200:
        return np.nan
    step = np.min(np.diff(v))
    return float(step)  # image = counts * step, so var = step * mean


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--sigma", type=float, default=1.0)
    args = p.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    img_rows, det_rows = [], []
    for row in read_manifest(args.data, args.split):
        image, truth = read_sample(args.data, row)
        for method, smoothing in [("raw", 0.0), ("gaussian", args.sigma)]:
            res = predict(image, smoothing)
            xy, conf = res["xy"], res["confidence"]
            model, z, crowded = image_features(image, xy)
            m = localization_metrics(xy, truth)
            pairs, _ = match_coordinates(xy, truth)
            is_tp = np.zeros(len(xy), bool)
            if len(pairs):
                is_tp[pairs[:, 0]] = True
            img_rows.append(
                {
                    "image_id": row["image_id"],
                    "group_id": row["group_id"],
                    "noise_level": row["noise_level"],
                    "method": method,
                    "n_det": len(xy),
                    "n_true": len(truth),
                    "a": model[0],
                    "b": model[1],
                    "a_quant": quantization_a(image),
                    "mean_intensity": float(image.mean()),
                    "starter_conf": res["image_confidence"],
                    **{k: m[k] for k in ["tp", "fp", "fn", "f1", "mean_error_px"]},
                }
            )
            for k in range(len(xy)):
                det_rows.append(
                    {
                        "image_id": row["image_id"],
                        "method": method,
                        "x": xy[k, 0],
                        "y": xy[k, 1],
                        "starter_conf": conf[k],
                        "z": z[k],
                        "crowded": bool(crowded[k]),
                        "is_tp": bool(is_tp[k]),
                    }
                )
    pd.DataFrame(img_rows).to_csv(out / "features_images.csv", index=False)
    pd.DataFrame(det_rows).to_csv(out / "features_detections.csv", index=False)
    print(out, len(img_rows), "image rows", len(det_rows), "detections")


if __name__ == "__main__":
    main()
