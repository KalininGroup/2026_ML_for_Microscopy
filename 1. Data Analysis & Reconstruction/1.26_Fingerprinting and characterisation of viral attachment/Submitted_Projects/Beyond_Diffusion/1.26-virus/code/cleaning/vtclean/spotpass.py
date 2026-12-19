"""Movie-by-movie pass over the spot-level data.

Produces, without ever holding the whole 26.6 M-point dataset in memory:
  * per-track QC metrics independently recomputed from the detected frame sequence
  * per-segment QC metrics for both the "All" and "Land" segmentations

Results are cached to Parquet.  Threshold-independent metrics and the
window-dependent local-gap metrics are cached separately, the latter keyed on
LOCAL_WINDOW_S and BAD_WINDOW_GAP_THRESHOLD so that changing either forces a
correct recomputation.
"""
from __future__ import annotations

import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from . import gapqc

SPOT_COLS = ["track_id", "frame", "time_s", "x", "y"]

SEG_KEY_COLS = ["track_id", "analysis", "seg_idx"]
SEG_IN_COLS = SEG_KEY_COLS + ["start_idx", "end_idx", "n_points",
                              "start_frame", "end_frame", "movie_id"]


def _movie_file_map(root: Path) -> pd.DataFrame:
    """movie_id -> absolute path of its spot parquet file (+ frame interval, well)."""
    wells = pd.read_csv(root / "metadata" / "wells.csv")[["well_id", "folder"]]
    movies = pd.read_csv(root / "metadata" / "movies.csv")[
        ["movie_id", "well_id", "frame_interval_s", "qc_pass", "n_spots", "n_tracks"]]
    m = movies.merge(wells, on="well_id", how="left")
    m["path"] = [str(root / "wells" / f / "spots" / f"{mid}.parquet")
                 for f, mid in zip(m.folder, m.movie_id)]
    return m


def _process_movie(path: str, movie_id: str, frame_interval_s: float, W: int,
                   bad_threshold: float, segs: pd.DataFrame
                   ) -> tuple[pd.DataFrame, pd.DataFrame]:
    sp = pd.read_parquet(path, columns=SPOT_COLS)
    n_rows_raw = len(sp)

    # ---- file-order temporal ordering check (before sorting) ----------------
    if n_rows_raw > 1:
        same_file = sp["track_id"].values[1:] == sp["track_id"].values[:-1]
        unsorted_in_file = ((np.diff(sp["frame"].values) < 0) & same_file)
        n_unsorted = pd.Series(unsorted_in_file).groupby(
            sp["track_id"].values[1:][unsorted_in_file] if unsorted_in_file.any() else []
        ).size() if unsorted_in_file.any() else None
    else:
        n_unsorted = None

    sp = sp.sort_values(["track_id", "frame"], kind="stable").reset_index(drop=True)
    uniq, codes = np.unique(sp["track_id"].to_numpy(), return_inverse=True)
    codes = codes.astype(np.int64)
    T = len(uniq)
    frames = sp["frame"].to_numpy().astype(np.int64)
    times = sp["time_s"].to_numpy().astype(np.float64)
    xs = sp["x"].to_numpy().astype(np.float64)
    ys = sp["y"].to_numpy().astype(np.float64)

    # ---- track-level frame-sequence metrics ---------------------------------
    tm = gapqc.track_frame_metrics(codes, frames, T, frame_interval_s)

    # ---- coordinate / timestamp validity ------------------------------------
    bad_xy = ~(np.isfinite(xs) & np.isfinite(ys))
    n_bad_xy = np.bincount(codes[bad_xy], minlength=T).astype(np.int64)
    bad_t = ~np.isfinite(times)
    n_bad_time = np.bincount(codes[bad_t], minlength=T).astype(np.int64)

    dev = np.abs(times - frames * float(frame_interval_s))
    dev[~np.isfinite(dev)] = np.inf
    max_time_frame_dev = gapqc._group_reduce(dev, codes, T, "max", np.nan)

    if n_rows_raw > 1:
        same = codes[1:] == codes[:-1]
        dt_back = (np.diff(times) < 0) & same
        n_time_decrease = np.bincount(codes[1:][dt_back], minlength=T).astype(np.int64)
    else:
        n_time_decrease = np.zeros(T, dtype=np.int64)

    n_unsorted_arr = np.zeros(T, dtype=np.int64)
    if n_unsorted is not None:
        pos = pd.Index(uniq).get_indexer(n_unsorted.index)
        ok = pos >= 0
        n_unsorted_arr[pos[ok]] = n_unsorted.to_numpy()[ok]

    first_time = np.zeros(T)
    pts_off = gapqc.group_offsets(tm["n_spots_obs"])
    ne = tm["n_spots_obs"] > 0
    first_time[ne] = times[pts_off[ne]]

    # ---- occupancy mask + track local-gap metrics ---------------------------
    mask_off, _mask, csum = gapqc.occupancy_mask(
        codes, frames, tm["first_frame_obs"], tm["expected_frames_obs"])
    win = gapqc.window_metrics(mask_off, tm["expected_frames_obs"], csum,
                               W, bad_threshold, T)

    tdf = pd.DataFrame({"track_id": uniq, "movie_id": movie_id,
                        "window_W": W, "frame_interval_s_movie": frame_interval_s})
    for k, v in tm.items():
        tdf[k] = v
    for k, v in win.items():
        tdf[k] = v
    tdf["n_bad_xy_spots"] = n_bad_xy
    tdf["n_bad_time_spots"] = n_bad_time
    tdf["n_time_decrease"] = n_time_decrease
    tdf["n_unsorted_in_file"] = n_unsorted_arr
    tdf["max_time_frame_dev_s"] = max_time_frame_dev
    tdf["first_detected_time_s"] = first_time

    # ---- segment-level metrics ----------------------------------------------
    if len(segs):
        seg_code = pd.Index(uniq).get_indexer(segs["track_id"].to_numpy())
        sm = gapqc.segment_metrics(
            seg_code.astype(np.int64),
            segs["start_idx"].to_numpy(dtype="float64"),
            segs["end_idx"].to_numpy(dtype="float64"),
            pts_off, frames, codes, tm["n_spots_obs"], mask_off,
            tm["first_frame_obs"], csum, W, bad_threshold, frame_interval_s)
        sdf = segs[SEG_KEY_COLS].reset_index(drop=True).copy()
        sdf["movie_id"] = movie_id
        sdf["window_W"] = W
        for k, v in sm.items():
            sdf[k] = v
        sdf["seg_track_has_spots"] = seg_code >= 0
    else:
        sdf = pd.DataFrame(columns=SEG_KEY_COLS)

    return tdf, sdf


def run_spot_pass(cfg, force: bool = False, verbose: bool = True
                  ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Run (or load from cache) the full spot-level pass.

    Returns (track_spot_qc, segment_qc, file_errors).
    """
    cache = cfg.cache_path
    cache.mkdir(parents=True, exist_ok=True)
    key = cfg.local_gap_cache_key()
    f_tracks = cache / f"spotpass_tracks__{key}.parquet"
    f_segs = cache / f"spotpass_segments__{key}.parquet"
    f_err = cache / f"spotpass_errors__{key}.csv"

    if not force and f_tracks.exists() and f_segs.exists():
        if verbose:
            print(f"[spot-pass] using cache {f_tracks.name}")
        err = pd.read_csv(f_err) if f_err.exists() else pd.DataFrame()
        return pd.read_parquet(f_tracks), pd.read_parquet(f_segs), err

    root = cfg.root_path
    mm = _movie_file_map(root)
    segs_all = pd.read_parquet(root / "tables" / "segments_all.parquet",
                               columns=SEG_IN_COLS)
    seg_by_movie = {k: v for k, v in segs_all.groupby("movie_id", sort=False)}

    t_out, s_out, errors = [], [], []
    t0 = time.time()
    for i, r in enumerate(mm.itertuples(), 1):
        W = cfg.window_size(r.frame_interval_s)
        try:
            if not Path(r.path).exists():
                raise FileNotFoundError(r.path)
            tdf, sdf = _process_movie(
                r.path, r.movie_id, float(r.frame_interval_s), W,
                cfg.BAD_WINDOW_GAP_THRESHOLD,
                seg_by_movie.get(r.movie_id, segs_all.iloc[:0]))
            t_out.append(tdf)
            if len(sdf):
                s_out.append(sdf)
        except Exception as e:  # noqa: BLE001 - we must report, never silently skip
            errors.append({"movie_id": r.movie_id, "path": r.path,
                           "error": f"{type(e).__name__}: {e}",
                           "traceback": traceback.format_exc()})
            if verbose:
                print(f"  !! ERROR on {r.movie_id}: {type(e).__name__}: {e}")
        if verbose and (i % 25 == 0 or i == len(mm)):
            print(f"[spot-pass] {i}/{len(mm)} movies  ({time.time() - t0:.0f}s)")

    tracks = pd.concat(t_out, ignore_index=True) if t_out else pd.DataFrame()
    segments = pd.concat(s_out, ignore_index=True) if s_out else pd.DataFrame()
    err_df = pd.DataFrame(errors)

    tracks.to_parquet(f_tracks, index=False)
    segments.to_parquet(f_segs, index=False)
    if len(err_df):
        err_df.to_csv(f_err, index=False)
    if verbose:
        print(f"[spot-pass] done: {len(tracks):,} tracks, {len(segments):,} segments, "
              f"{len(err_df)} file errors, {time.time() - t0:.0f}s")
    return tracks, segments, err_df
