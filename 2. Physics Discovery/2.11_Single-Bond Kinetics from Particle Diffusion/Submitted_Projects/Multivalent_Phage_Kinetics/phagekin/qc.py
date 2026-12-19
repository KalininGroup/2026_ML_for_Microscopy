"""Stage 1: data validation and quality-control summaries.

Model-free motion statistics
----------------------------
For a 1-D increment series dx_n = sqrt(2 D dt) xi_n + (e_n - e_{n-1}) with i.i.d. localisation
error e ~ N(0, s^2) (no motion blur), the covariance-based estimator (Vestergaard et al. 2014) gives

    <dx_n^2>          = 2 D dt + 2 s^2
    <dx_n dx_{n+1}>   = -s^2

so  s^2_eff = -<dx_n dx_{n+1}>  and  D_cve = (<dx^2> + 2<dx_n dx_{n+1}>) / (2 dt).
Here D_cve is a population average over the (unknown) bond mixture, and s^2_eff absorbs both
static localisation error and any fast anticorrelated wobble around the anchors. These are used
only as QC / condition fingerprints, not as final estimates.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import DT_RTOL
from .io import add_steps


END_TOL_FRAMES = 3  # a track whose last observation is within this many frames of the movie end is right-censored


def track_table(df: pd.DataFrame, n_frames: int) -> pd.DataFrame:
    """One row per track: length, span, gaps, censoring flags, first/last time (and bonds if labelled)."""
    g = df.groupby("track_id", sort=True)
    agg = dict(n_obs=("frame", "size"), first_frame=("frame", "min"), last_frame=("frame", "max"),
               t_first=("t_s", "min"), t_last=("t_s", "max"))
    if "bonds" in df:
        agg.update(k_first=("bonds", "first"), k_last=("bonds", "last"), k_max=("bonds", "max"))
    tt = g.agg(**agg).reset_index()
    tt["span_frames"] = tt["last_frame"] - tt["first_frame"] + 1
    tt["n_missing"] = tt["span_frames"] - tt["n_obs"]
    tt["starts_at_movie_start"] = tt["first_frame"] <= df["frame"].min()
    tt["ends_at_movie_end"] = tt["last_frame"] >= n_frames - 1 - END_TOL_FRAMES  # right-censored
    return tt


def _lag1_products(df_steps: pd.DataFrame, nominal: np.ndarray) -> np.ndarray:
    """Products dx_n*dx_{n+1} and dy_n*dy_{n+1} for consecutive nominal steps within a track."""
    dx, dy = df_steps["dx"].to_numpy(), df_steps["dy"].to_numpy()
    ok = nominal[1:] & nominal[:-1]  # both steps nominal => both inside the same track
    return np.r_[dx[1:][ok] * dx[:-1][ok], dy[1:][ok] * dy[:-1][ok]]


def movie_summary(df: pd.DataFrame, meta: pd.Series) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Return (movie-level dict, track table, step frame) for one movie."""
    s = add_steps(df)
    n_frames = int(meta["n_frames"])
    dt_meta = float(meta["dt_s"])
    tt = track_table(df, n_frames)

    has = s["dt"].notna().to_numpy()
    dt = s["dt"].to_numpy()
    dframe = s["dframe"].to_numpy()
    nominal = has & (np.abs(dt - dt_meta) <= DT_RTOL * dt_meta)

    # time-axis consistency: t_s should equal frame * dt (up to an offset)
    off = (df["t_s"] - df["frame"] * dt_meta).to_numpy()

    field = meta.get("field_um", np.nan)
    x, y = df["x_um"].to_numpy(), df["y_um"].to_numpy()
    outside = np.nan if pd.isna(field) else float(np.mean((x < 0) | (y < 0) | (x > field) | (y > field)))

    dxn = np.r_[s["dx"].to_numpy()[nominal], s["dy"].to_numpy()[nominal]]
    m2 = float(np.mean(dxn ** 2)) if dxn.size else np.nan
    c1 = float(np.mean(_lag1_products(s, nominal))) if nominal.sum() > 2 else np.nan
    kurt = float(np.mean(dxn ** 4) / m2 ** 2) if dxn.size else np.nan  # 3 for a single Gaussian

    r = dict(
        movie_id=meta["movie_id"], split=meta["split"], condition_id=meta.get("condition_id", None),
        dt_meta=dt_meta, n_frames=n_frames, label_fraction=meta["label_fraction"],
        n_tracks_meta=int(meta["n_tracks"]), n_tracks_obs=len(tt), n_rows=len(df),
        dup_track_frame=int(df.duplicated(["track_id", "frame"]).sum()),
        nonpositive_dt=int(np.sum(has & (dt <= 0))),
        nan_coords=int(np.isnan(x).sum() + np.isnan(y).sum()),
        t_offset_min=float(off.min()), t_offset_max=float(off.max()),
        dt_median=float(np.nanmedian(dt)) if has.any() else np.nan,
        frac_steps_nominal=float(nominal.sum() / max(has.sum(), 1)),
        frac_steps_gap=float(np.mean(dframe[has] > 1)) if has.any() else np.nan,
        max_gap_frames=float(np.nanmax(dframe)) if has.any() else np.nan,
        dt_equals_dframe_x_dt=bool(np.allclose(dt[has], dframe[has] * dt_meta, rtol=1e-6, atol=1e-6)),
        frame_min=int(df["frame"].min()), frame_max=int(df["frame"].max()),
        t_max=float(df["t_s"].max()),
        x_min=float(x.min()), x_max=float(x.max()), y_min=float(y.min()), y_max=float(y.max()),
        frac_outside_field=outside,
        len_median=float(tt["n_obs"].median()), len_mean=float(tt["n_obs"].mean()),
        len_min=int(tt["n_obs"].min()), len_max=int(tt["n_obs"].max()),
        frac_tracks_lt10=float(np.mean(tt["n_obs"] < 10)),
        frac_tracks_start0=float(tt["starts_at_movie_start"].mean()),
        frac_tracks_censored_end=float(tt["ends_at_movie_end"].mean()),
        frac_tracks_with_gaps=float(np.mean(tt["n_missing"] > 0)),
        D_1step_app=m2 / (2 * dt_meta),              # per-axis <dx^2>/(2dt): includes noise
        sigma2_eff_cve=-c1,                           # um^2
        D_cve=(m2 + 2 * c1) / (2 * dt_meta),
        step_kurtosis=kurt,
    )
    if "bonds" in df:
        b = df["bonds"].to_numpy()
        db = s["bonds"].diff().to_numpy()
        same = np.r_[False, df["track_id"].to_numpy()[1:] == df["track_id"].to_numpy()[:-1]]
        jumps = np.abs(db[same])
        r.update(bonds_min=int(b.min()), bonds_max=int(b.max()),
                 frac_label_jump_gt1=float(np.mean(jumps > 1)),
                 n_up=int(np.sum(db[same] > 0)), n_down=int(np.sum(db[same] < 0)),
                 frac_first_k1=float(np.mean(tt["k_first"] == 1)),
                 frac_last_k1_uncensored=float(np.mean(tt.loc[~tt["ends_at_movie_end"], "k_last"] == 1)),
                 max_k_last_uncensored=int(tt.loc[~tt["ends_at_movie_end"], "k_last"].max()),
                 n_jump_gt1_nogap=int(np.sum((jumps > 1) & (s["dframe"].to_numpy()[same] == 1))),
                 n_steps_nogap=int(np.sum(s["dframe"].to_numpy()[same] == 1)))
        for k in range(1, int(meta.get("max_multivalency", b.max())) + 1):
            r[f"occ_k{k}"] = float(np.mean(b == k))
    return r, tt, s
