"""Statistics for positive, full-field watershed IDs in pixel units."""

import numpy as np
import pandas as pd


def describe(labels):
    if (
        labels.ndim != 2
        or labels.size == 0
        or labels.dtype.kind not in "iu"
        or labels.min() < 1
    ):
        raise ValueError("A complete positive integer partition is required")
    ids, area = np.unique(labels, return_counts=True)
    border = np.isin(
        ids, np.unique(np.r_[labels[0], labels[-1], labels[:, 0], labels[:, -1]])
    )
    diam = 2 * np.sqrt(area / np.pi)
    lo, mid, hi = np.percentile(diam, [25, 50, 75])
    return dict(
        q25=lo,
        D50=mid,
        q75=hi,
        IQR=hi - lo,
        interior=np.median(diam[~border]) if (~border).any() else np.nan,
        RMS=2 * np.sqrt(labels.size / (np.pi * len(ids))),
        border_pct=100 * border.mean(),
        density_per_10000=1e4 * len(ids) / labels.size,
    )


def paired(frame):
    part = frame[frame.setting.isin(["combination", "spacing_zero"])]
    if not len(part) or not part.groupby("image").setting.nunique().eq(2).all():
        raise ValueError("Missing spacing control")
    x = part.set_index(["image", "setting"]).unstack("setting")
    if (
        not (x.raw.combination == x.raw.spacing_zero).all()
        or not (x.regions.spacing_zero == x.raw.spacing_zero).all()
    ):
        raise ValueError("Inconsistent marker counts")
    if not (
        (x.sigma.combination == x.sigma.spacing_zero)
        & (x.depth.combination == x.depth.spacing_zero)
        & (x.distance.combination == 6)
        & (x.distance.spacing_zero == 0)
    ).all():
        raise ValueError("Expected matched 0 and 6 px settings")
    result = pd.DataFrame(index=x.index)
    for col in ["D50", "interior", "RMS", "regions", "IQR"]:
        result[col + "_6minus0"] = x[col].combination - x[col].spacing_zero
    result["pct_D50"] = 100 * result.D50_6minus0 / x.D50.spacing_zero
    result["residual_px"] = x.D50.combination - x.D50.spacing_zero * np.sqrt(
        x.regions.spacing_zero / x.regions.combination
    )
    return result.reset_index()
