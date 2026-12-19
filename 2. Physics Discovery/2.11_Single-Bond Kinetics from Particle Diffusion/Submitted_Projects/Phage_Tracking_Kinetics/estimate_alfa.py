import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path
from scipy.linalg import expm
from scipy.optimize import minimize
import os
from scipy.optimize import curve_fit

ROOT = Path(".")
all_summaries = []





def msd_fit_D_sigma(df_sub, dt, max_lag=5):
    """Fit MSD(τ) = 4Dτ + 4σ² over lags 1..max_lag within each track.
    Returns D (um^2/s), sigma (um), and the per-lag MSD table."""
    msd = {lag: [] for lag in range(1, max_lag + 1)}
    for _, g in df_sub.groupby("track_id"):
        g = g.sort_values("frame")
        x, y, f = g["x_um"].to_numpy(), g["y_um"].to_numpy(), g["frame"].to_numpy()
        for lag in msd:
            if len(g) <= lag:
                continue
            # only use pairs that are exactly `lag` frames apart (no gaps)
            ok = (f[lag:] - f[:-lag]) == lag
            r2 = (x[lag:] - x[:-lag])**2 + (y[lag:] - y[:-lag])**2
            msd[lag].extend(r2[ok])
    lags = np.array([l for l in msd if len(msd[l]) > 0])
    msd_mean = np.array([np.mean(msd[l]) for l in lags])
    n = np.array([len(msd[l]) for l in lags])
    slope, intercept = np.polyfit(lags * dt, msd_mean, 1, w=np.sqrt(n))
    D = slope / 4
    sigma = np.sqrt(max(intercept, 0) / 4)
    return D, sigma, pd.DataFrame({"lag": lags, "msd": msd_mean, "n": n})



conditions = pd.read_csv(ROOT / "conditions.csv")

bond_examples_metadata = pd.read_csv(ROOT / "examples_bonds/movies.csv")

# Shared columns
shared = sorted(set(conditions.columns) & set(bond_examples_metadata.columns))


# Pick the key (edit if needed)
key = shared[0] if len(shared) == 1 else shared
bond_with_cond = bond_examples_metadata.merge(
    conditions, on=key, how="left", indicator=False
)


for file in bond_with_cond["movie_id"]:
    df = pd.read_parquet(ROOT / "examples_bonds/tracks" / f"{file}.parquet")
    df = df.sort_values(["track_id", "frame"]).copy()
    dt = bond_with_cond.loc[bond_with_cond["movie_id"] == file, "dt_s"].iloc[0]

    # --- segment id: new segment whenever track_id or bonds changes ---
    change = (df["track_id"] != df["track_id"].shift()) | (df["bonds"] != df["bonds"].shift())
    df["seg_id"] = change.cumsum()

    # --- single-frame steps within a segment ---
    g = df.groupby("seg_id")
    df["dx"] = g["x_um"].diff()
    df["dy"] = g["y_um"].diff()
    df["dframe"] = g["frame"].diff()
    df["r2"] = df["dx"]**2 + df["dy"]**2
    df["displacement"] = np.sqrt(df["r2"])

    steps = df.dropna(subset=["r2", "bonds"])
    steps = steps[steps["dframe"] == 1]

    # --- (1) naive per-bond-count D from single-step MSD ---
    summary = steps.groupby("bonds").agg(
        n_steps=("r2", "size"),
        n_tracks=("track_id", "nunique"),
        mean_displacement=("displacement", "mean"),
        median_displacement=("displacement", "median"),
        msd_1step=("r2", "mean"),
        sem_r2=("r2", lambda s: s.std() / np.sqrt(len(s))),
    ).reset_index()
    summary["D_app"] = summary["msd_1step"] / (4 * dt)
    summary["D_app_sem"] = summary["sem_r2"] / (4 * dt)

    # --- (2) noise-corrected D via MSD-vs-lag fit, per bond count ---
    fits = []
    for k, sub in df.dropna(subset=["bonds"]).groupby("bonds"):
        D_fit, sigma_fit, _ = msd_fit_D_sigma(sub, dt, max_lag=5)
        fits.append({"bonds": k, "D_fit": D_fit, "sigma_loc_um": sigma_fit})
    summary = summary.merge(pd.DataFrame(fits), on="bonds", how="left")

    summary["movie"] = file
    summary["particle"] = bond_with_cond.loc[bond_with_cond["movie_id"] == file, "particle"].iloc[0]
    summary["dt_s"] = dt
    all_summaries.append(summary)


all_summaries = pd.concat(all_summaries, ignore_index=True)



def fit_movie(g, dcol="D_app", semcol="D_app_sem", fix_D1=True):
    g = g.sort_values("bonds")
    k = g["bonds"].to_numpy(float)
    D = g[dcol].to_numpy(float)
    sig = g[semcol].to_numpy(float) if semcol else None

    D1_meas = D[k == 1][0]          # measured D at 1 bond

    if fix_D1:
        m = k > 1                   # k=1 point is matched exactly, so fit the rest
        popt, pcov = curve_fit(lambda k, a: D1_meas / k**a,
                               k[m], D[m], p0=[1.0],
                               sigma=None if sig is None else sig[m])
        a, a_err = popt[0], np.sqrt(pcov[0, 0])
        D1 = D1_meas
    else:
        popt, pcov = curve_fit(lambda k, D1, a: D1 / k**a,
                               k, D, p0=[D1_meas, 1.0], sigma=sig)
        D1, a = popt
        a_err = np.sqrt(pcov[1, 1])

    resid = D - D1 / k**a
    return pd.Series({
        "D1": D1,
        "a": a,
        "a_err": a_err,
        "max_rel_resid": np.max(np.abs(resid / D)),  # quick goodness-of-fit check
        "n_points": len(k),
    })
    




fits = (all_summaries.groupby(["movie", "particle"])
          .apply(fit_movie, fix_D1=True)     # or fix_D1=False
          .reset_index())
print(fits)


print(np.mean(fits['a']), np.sum(fits['a_err'])/3)