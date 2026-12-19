"""2.11 baseline pipeline: (1) classify bonds from local mobility; (2) estimate kinetics.
Validation: bonds against examples_bonds; kinetics against examples_kinetics (same conditions)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = (
    Path(__file__).parent.parent
    / "data"
    / "Phage_tracking_kinetics_hackaton"
    / "public"
)
sep = lambda t: print(f"\n{'=' * 70}\n{t}\n{'=' * 70}")


def local_D(df, lags=range(1, 8), win=9):
    """D per position (MSD slope through the origin) + rolling median per track."""
    out = []
    for tid, g in df.groupby("track_id", sort=False):
        g = g.sort_values("frame")
        xy = g[["x_um", "y_um"]].to_numpy()
        dt = (g.t_s.iloc[1] - g.t_s.iloc[0]) if len(g) > 1 else 1.0
        n = len(xy)
        num = np.zeros(n)
        den = 0.0
        for lag in lags:
            if n > lag:
                d2 = ((xy[lag:] - xy[:-lag]) ** 2).sum(axis=1)
                num[: n - lag] += lag * d2
                den += lag * lag
        D = num / (4 * dt * den) if den > 0 else np.full(n, np.nan)
        s = pd.Series(D)
        Dsm = s.rolling(win, center=True, min_periods=1).median().to_numpy()
        out.append(
            pd.DataFrame(
                {
                    "track_id": tid,
                    "frame": g.frame.to_numpy(),
                    "D_local": D,
                    "D_smooth": Dsm,
                    "bonds": g.bonds.to_numpy() if "bonds" in g else np.nan,
                }
            )
        )
    return pd.concat(out, ignore_index=True)


def fit_Dk(medians: pd.Series):
    """Fit log D = a - b log k over D(k) medians."""
    ks = medians.index.to_numpy(float)
    y = np.log(medians.to_numpy(float))
    b, a = np.polyfit(np.log(ks), y, 1)
    return a, -b  # a = log A, b = alpha


def predict_bonds(d: pd.DataFrame, a: float, alpha: float, N: int) -> pd.DataFrame:
    """k predicted per position from D_smooth, with a median filter on k."""
    d = d.copy()
    with np.errstate(divide="ignore", invalid="ignore"):
        k = np.exp((a - np.log(np.clip(d.D_smooth, 1e-4, None))) / alpha)
    d["k_pred"] = np.clip(np.round(k), 1, N)
    # median filter on k per track (window 7)
    d["k_smooth"] = (
        d.groupby("track_id")
        .k_pred.transform(lambda s: s.rolling(7, center=True, min_periods=1).median())
        .astype(int)
    )
    return d


# ------------------------------------------------- 1. learn D(k) from examples_bonds
sep("1. D(k) SHAPE learned from examples_bonds")
bdir = ROOT / "examples_bonds" / "tracks"
bmovies = pd.read_csv(ROOT / "examples_bonds" / "movies.csv")
med_by_k = []
for mid in bmovies.movie_id:
    df = pd.read_parquet(bdir / f"{mid}.parquet")
    d = local_D(df)
    med_by_k.append(d.groupby("bonds").D_local.median())
glob = pd.concat(med_by_k, axis=1).mean(axis=1)
a, alpha = fit_Dk(glob)
print(
    f"D(k) = exp({a:.3f}) * k^(-{alpha:.3f})  =>  A={np.exp(a):.3f} um2/s, alpha={alpha:.3f}"
)
print("learned medians:", {int(k): round(v, 3) for k, v in glob.items()})

# ------------------------------------------------- 2. validate bonds classifier
sep("2. BONDS CLASSIFIER VALIDATION (vs truth)")
for mid in bmovies.movie_id:
    df = pd.read_parquet(bdir / f"{mid}.parquet")
    d = local_D(df)
    p = predict_bonds(d, a, alpha, N=6)
    exact = (p.k_smooth == p.bonds).mean()
    mae = (p.k_smooth - p.bonds).abs().mean()
    # also without smoothing, to see the filter effect
    exact_raw = (p.k_pred.round() == p.bonds).mean()
    print(
        f"{mid}: exact (smoothed)={exact:.3f}, MAE={mae:.3f} | exact (raw)={exact_raw:.3f}"
    )

# ------------------------------------------------- 3. validate kinetics estimation
sep("3. KINETICS VALIDATION (vs truth, examples_kinetics movies)")
kdir = ROOT / "examples_kinetics" / "tracks"
kmovies = pd.read_csv(ROOT / "examples_kinetics" / "movies.csv")
truth = pd.read_csv(ROOT / "examples_kinetics" / "kinetics.csv").set_index("movie_id")

for mid in kmovies.movie_id:
    df = pd.read_parquet(kdir / f"{mid}.parquet")
    dt = kmovies.set_index("movie_id").loc[mid, "dt_s"]
    d = local_D(df)
    p = predict_bonds(d, a, alpha, N=6)
    d = p
    total_frames = d.groupby("track_id").frame.apply(lambda s: s.max() - s.min()).sum()
    d = d.sort_values(["track_id", "frame"])
    d["prev"] = d.groupby("track_id").k_smooth.shift()
    ev = d[d.prev.notna()]
    gains = (ev.k_smooth > ev.prev).sum()
    losses = (ev.k_smooth < ev.prev).sum()
    mean_k = d.k_smooth.mean()
    mean_free = 6 - mean_k
    kon_est = (gains / total_frames) / dt / mean_free
    loss_rate = (losses / total_frames) / dt
    koff_kdig_est = loss_rate / mean_k
    D_anchor_est = d.loc[d.k_smooth == 1, "D_smooth"].median()
    t = truth.loc[mid]
    print(
        f"\n{mid} (condition {kmovies.set_index('movie_id').loc[mid, 'condition_id']}, dt={dt}):"
    )
    print(
        f"  kon:      true={t.kon:.4f}  est={kon_est:.4f}  err_log10={abs(np.log10((kon_est + 1e-4) / (t.kon + 1e-4))):.3f}"
    )
    print(
        f"  koff+kdig: true={t.koff + t.kdig:.4f}  est={koff_kdig_est:.4f}  err_log10={abs(np.log10((koff_kdig_est + 1e-4) / (t.koff + t.kdig + 1e-4))):.3f}"
    )
    print(f"    (koff true={t.koff:.4f}, kdig true={t.kdig:.4f})")
    print(
        f"  D_anchor: true={t.D_anchor:.3f}  est={D_anchor_est:.3f}  err_log10={abs(np.log10((D_anchor_est + 1e-3) / (t.D_anchor + 1e-3))):.3f}"
    )
    print(
        f"  mean_k={mean_k:.2f}, gains/frame={gains / total_frames:.4f}, losses/frame={losses / total_frames:.4f}"
    )
