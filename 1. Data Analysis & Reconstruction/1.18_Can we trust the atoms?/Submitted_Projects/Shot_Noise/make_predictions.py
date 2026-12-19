"""Write challenge-format prediction CSVs using the frozen noise-aware scores.

Methods written:
  raw, gaussian     starter detections, image_confidence = estimated precision
  raw_zfilter       raw detections with z <= Z_CRIT removed, same confidence
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

Z_CRIT = 5.0


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--features", required=True)
    p.add_argument("--out", required=True)
    args = p.parse_args(argv)
    feat = Path(args.features)
    I = pd.read_csv(feat / "features_images.csv")
    D = pd.read_csv(feat / "features_detections.csv")
    rows = []
    variants = [("raw", "raw", False), ("gaussian", "gaussian", False), ("raw_zfilter", "raw", True)]
    for name, source, filt in variants:
        for image_id in I[I.method == source].image_id:
            d = D[(D.image_id == image_id) & (D.method == source)]
            conf = float((d.z > Z_CRIT).mean()) if len(d) else 0.0
            if filt:
                d = d[d.z > Z_CRIT]
            if not len(d):
                rows.append({"image_id": image_id, "method": name, "x": "", "y": "",
                             "confidence": "", "image_confidence": conf})
                continue
            prob = 1 / (1 + np.exp(-(d.z.to_numpy() - Z_CRIT)))
            for (x, y), c in zip(d[["x", "y"]].to_numpy(), prob):
                rows.append({"image_id": image_id, "method": name, "x": x, "y": y,
                             "confidence": c, "image_confidence": conf})
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(args.out, index=False)
    print(args.out, len(rows))


if __name__ == "__main__":
    main()
