"""Image-level confidence candidates built from detection-level features."""

import numpy as np
import pandas as pd


def image_scores(D, z_crit=4.0):
    g = D.groupby(["image_id", "method"])
    s = pd.DataFrame(
        {
            "median_z": g.z.median(),
            "est_precision": g.z.apply(lambda z: float((z > z_crit).mean())),
            "est_precision_lattice": g.apply(
                lambda d: float(((d.z > z_crit) & ~d.crowded).mean())
            ),
        }
    )
    return s.reset_index()


def selective(df, score, fractions=(0.25, 0.5, 0.75), min_f1=0.8):
    d = df.sort_values([score, "image_id"], ascending=[False, True])
    fail = (d.f1 < min_f1).to_numpy()
    out = {}
    for f in fractions:
        n = max(1, int(np.ceil(len(d) * f)))
        out[f"fail@{int(f*100)}"] = fail[:n].mean()
    # area under risk-coverage curve (lower is better)
    out["AURC"] = np.mean(np.cumsum(fail) / np.arange(1, len(fail) + 1))
    return out
