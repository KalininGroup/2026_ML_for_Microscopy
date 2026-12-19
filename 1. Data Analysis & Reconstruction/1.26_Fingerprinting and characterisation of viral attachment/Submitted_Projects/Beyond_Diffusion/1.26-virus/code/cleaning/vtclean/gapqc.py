"""Vectorised numpy kernels for missing-frame / gap quality control.

Conventions
-----------
* Spots of one movie are sorted by (track_id, frame); ``codes`` is a contiguous
  0..T-1 integer code per track in that sorted order.
* "expected frames" of a track = last_frame - first_frame + 1.
* The occupancy mask uses 0 = detected, 1 = missing, exactly as specified.
* Segment ``start_idx`` / ``end_idx`` are 1-based indices into the track's
  frame-sorted detected points (NOT absolute frame numbers).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- utils
def group_offsets(counts: np.ndarray) -> np.ndarray:
    """Start offset of each group given its size (groups are contiguous)."""
    off = np.zeros(len(counts), dtype=np.int64)
    if len(counts) > 1:
        np.cumsum(counts[:-1], out=off[1:])
    return off


def ranges_to_indices(starts: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Concatenate arange(s, s+l) for every (start, length) pair, vectorised.

    Zero-length ranges are skipped.  Returns an int64 array of total length
    ``lengths.sum()``.
    """
    starts = np.asarray(starts, dtype=np.int64)
    lengths = np.asarray(lengths, dtype=np.int64)
    keep = lengths > 0
    starts, lengths = starts[keep], lengths[keep]
    total = int(lengths.sum())
    if total == 0:
        return np.empty(0, dtype=np.int64)
    out = np.ones(total, dtype=np.int64)
    out[0] = starts[0]
    if len(starts) > 1:
        bounds = np.cumsum(lengths)[:-1]
        out[bounds] = starts[1:] - (starts[:-1] + lengths[:-1]) + 1
    return np.cumsum(out)


def _group_reduce(values: np.ndarray, codes: np.ndarray, n_groups: int,
                  how: str, fill=0.0) -> np.ndarray:
    """Reduce ``values`` by integer ``codes`` into a dense length-n_groups array."""
    out = np.full(n_groups, fill, dtype=np.float64)
    if len(values) == 0:
        return out
    s = pd.Series(values).groupby(codes, sort=True)
    if how == "max":
        res = s.max()
    elif how == "median":
        res = s.median()
    elif how == "p90":
        res = s.quantile(0.90)
    elif how == "sum":
        res = s.sum()
    else:  # pragma: no cover
        raise ValueError(how)
    out[res.index.to_numpy()] = res.to_numpy()
    return out


# --------------------------------------------------------- track-level gap metrics
def track_frame_metrics(codes: np.ndarray, frames: np.ndarray, n_tracks: int,
                        frame_interval_s: float) -> dict[str, np.ndarray]:
    """Per-track metrics derived from the frame-sorted detected frame sequence.

    All of these are threshold-independent and therefore cacheable.
    """
    counts = np.bincount(codes, minlength=n_tracks).astype(np.int64)
    off = group_offsets(counts)
    nonempty = counts > 0

    f_first = np.zeros(n_tracks, dtype=np.int64)
    f_last = np.zeros(n_tracks, dtype=np.int64)
    f_first[nonempty] = frames[off[nonempty]]
    f_last[nonempty] = frames[off[nonempty] + counts[nonempty] - 1]

    # consecutive frame differences, restricted to within-track pairs
    if len(frames) > 1:
        d_all = np.diff(frames)
        same = codes[1:] == codes[:-1]
        d = d_all[same]
        dc = codes[1:][same]
    else:
        d = np.empty(0, dtype=np.int64)
        dc = np.empty(0, dtype=np.int64)

    def bc(mask):
        return np.bincount(dc[mask], minlength=n_tracks).astype(np.int64)

    n_dup_frames = bc(d == 0)
    n_nonmono = bc(d < 0)
    n_pairs = bc(d == 1)
    n_gap_events = bc(d > 1)

    # largest frame step within a track -> max consecutive missing frames
    max_step = _group_reduce(d.astype(np.float64), dc, n_tracks, "max", fill=0.0)
    max_consec_missing = np.maximum(max_step - 1.0, 0.0)
    max_step_s = max_step * float(frame_interval_s)

    # valid consecutive triplets: three points in three consecutive frames
    if len(d) > 1:
        ok = d == 1
        tri = ok[:-1] & ok[1:] & (dc[:-1] == dc[1:])
        n_triplets = np.bincount(dc[:-1][tri], minlength=n_tracks).astype(np.int64)
    else:
        n_triplets = np.zeros(n_tracks, dtype=np.int64)

    # longest continuous detected stretch (in frames)
    longest_run_frames = np.where(counts > 0, 1, 0).astype(np.int64)
    if len(d) > 0:
        ok = d == 1
        brk = ~ok
        brk[0] = True
        if len(dc) > 1:
            brk[1:] |= dc[1:] != dc[:-1]
        run_id = np.cumsum(brk)
        if ok.any():
            run_df = pd.DataFrame({"c": dc[ok], "r": run_id[ok]})
            run_len = run_df.groupby(["c", "r"], sort=False).size()
            best = run_len.groupby(level=0).max()
            idx = best.index.to_numpy()
            longest_run_frames[idx] = best.to_numpy() + 1  # k pairs -> k+1 points
    longest_run_s = np.maximum(longest_run_frames - 1, 0) * float(frame_interval_s)

    expected = np.where(nonempty, f_last - f_first + 1, 0).astype(np.int64)
    n_unique = counts - n_dup_frames
    missing = expected - n_unique

    with np.errstate(divide="ignore", invalid="ignore"):
        gap_frac = np.where(expected > 0, missing / np.maximum(expected, 1), np.nan)

    return dict(
        n_spots_obs=counts,
        n_unique_frames_obs=n_unique,
        n_dup_frames_obs=n_dup_frames,
        n_nonmonotonic_obs=n_nonmono,
        first_frame_obs=f_first,
        last_frame_obs=f_last,
        expected_frames_obs=expected,
        missing_frames_obs=missing,
        gap_fraction_obs=gap_frac,
        max_consec_missing=max_consec_missing.astype(np.int64),
        max_step_s=max_step_s,
        n_gap_events=n_gap_events,
        longest_run_frames=longest_run_frames,
        longest_run_s=longest_run_s,
        n_valid_pairs=n_pairs,
        n_valid_triplets=n_triplets,
    )


def occupancy_mask(codes: np.ndarray, frames: np.ndarray, f_first: np.ndarray,
                   expected: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the concatenated 0=detected / 1=missing mask for all tracks.

    Returns (mask_offsets, mask, cumulative_sum_of_mask).
    """
    mask_off = group_offsets(expected)
    total = int(expected.sum())
    mask = np.ones(total, dtype=np.int8)
    if len(frames):
        pos = mask_off[codes] + (frames - f_first[codes])
        mask[pos] = 0
    csum = np.zeros(total + 1, dtype=np.int64)
    np.cumsum(mask, out=csum[1:])
    return mask_off, mask, csum


def window_metrics(unit_mask_start: np.ndarray, unit_len: np.ndarray, csum: np.ndarray,
                   W: int, bad_threshold: float, n_units: int) -> dict[str, np.ndarray]:
    """Sliding-window local gap density for arbitrary "units" (tracks or segments).

    ``unit_mask_start`` / ``unit_len`` describe each unit's slice of the shared
    occupancy mask.  The window advances by one frame and only complete windows
    are evaluated.  Units with ``unit_len < W`` get NaN metrics and are marked
    not evaluable.
    """
    evaluable = unit_len >= W
    n_win = np.where(evaluable, unit_len - W + 1, 0).astype(np.int64)

    out = dict(
        max_local_gap_density=np.full(n_units, np.nan),
        median_local_gap_density=np.full(n_units, np.nan),
        p90_local_gap_density=np.full(n_units, np.nan),
        n_evaluated_windows=n_win,
        n_bad_windows=np.zeros(n_units, dtype=np.int64),
        bad_window_fraction=np.full(n_units, np.nan),
        local_gap_evaluable=evaluable,
    )
    if not evaluable.any():
        return out

    eligible = np.flatnonzero(evaluable)
    p = ranges_to_indices(unit_mask_start[eligible], n_win[eligible])
    wfrac = (csum[p + W] - csum[p]) / float(W)
    wcode = np.repeat(eligible, n_win[eligible])

    out["max_local_gap_density"][eligible] = _group_reduce(
        wfrac, wcode, n_units, "max", np.nan)[eligible]
    out["median_local_gap_density"][eligible] = _group_reduce(
        wfrac, wcode, n_units, "median", np.nan)[eligible]
    out["p90_local_gap_density"][eligible] = _group_reduce(
        wfrac, wcode, n_units, "p90", np.nan)[eligible]

    bad = (wfrac > bad_threshold).astype(np.float64)
    nbad = _group_reduce(bad, wcode, n_units, "sum", 0.0).astype(np.int64)
    out["n_bad_windows"] = np.where(evaluable, nbad, 0)
    out["bad_window_fraction"][eligible] = (
        out["n_bad_windows"][eligible] / n_win[eligible])
    return out


# ------------------------------------------------------- segment-level gap metrics
def segment_metrics(seg_track_code: np.ndarray, start_idx: np.ndarray, end_idx: np.ndarray,
                    pts_off: np.ndarray, frames: np.ndarray, codes: np.ndarray,
                    n_spots_obs: np.ndarray, mask_off: np.ndarray, f_first: np.ndarray,
                    csum: np.ndarray, W: int, bad_threshold: float,
                    frame_interval_s: float) -> dict[str, np.ndarray]:
    """Per-segment gap QC computed from the detected point sequence.

    ``seg_track_code`` maps each segment to its track code (-1 if the track has no
    spot data).  Index bounds are validated; out-of-range segments get NaN.
    """
    n_seg = len(seg_track_code)
    valid = (
        (seg_track_code >= 0)
        & (start_idx >= 1)
        & (end_idx >= start_idx)
        & (end_idx <= np.where(seg_track_code >= 0, n_spots_obs[seg_track_code], 0))
    )

    gs = np.full(n_seg, -1, dtype=np.int64)
    ge = np.full(n_seg, -1, dtype=np.int64)
    gs[valid] = pts_off[seg_track_code[valid]] + start_idx[valid] - 1
    ge[valid] = pts_off[seg_track_code[valid]] + end_idx[valid] - 1

    seg_first_frame_obs = np.full(n_seg, np.nan)
    seg_last_frame_obs = np.full(n_seg, np.nan)
    seg_first_frame_obs[valid] = frames[gs[valid]]
    seg_last_frame_obs[valid] = frames[ge[valid]]

    n_points_obs = np.where(valid, end_idx - start_idx + 1, 0).astype(np.int64)
    expected = np.where(valid, seg_last_frame_obs - seg_first_frame_obs + 1, np.nan)
    missing = expected - n_points_obs
    with np.errstate(invalid="ignore"):
        gap_frac = np.where(expected > 0, missing / expected, np.nan)

    # within-track frame differences, sentinel -1 across track boundaries
    if len(frames) > 1:
        dg = np.diff(frames)
        dg = np.where(codes[1:] == codes[:-1], dg, -1)
    else:
        dg = np.empty(0, dtype=np.int64)

    cum_pair = np.zeros(len(dg) + 1, dtype=np.int64)
    if len(dg):
        np.cumsum(dg == 1, out=cum_pair[1:])
    if len(dg) > 1:
        tg = (dg[:-1] == 1) & (dg[1:] == 1)
        cum_tri = np.zeros(len(tg) + 1, dtype=np.int64)
        np.cumsum(tg, out=cum_tri[1:])
    else:
        cum_tri = np.zeros(1, dtype=np.int64)

    n_pairs = np.zeros(n_seg, dtype=np.int64)
    n_tri = np.zeros(n_seg, dtype=np.int64)
    v = valid & (ge > gs)
    n_pairs[v] = cum_pair[ge[v]] - cum_pair[gs[v]]
    v2 = valid & (ge - gs >= 2)
    n_tri[v2] = cum_tri[np.minimum(ge[v2] - 1, len(cum_tri) - 1)] - cum_tri[gs[v2]]

    # max consecutive missing frames inside the segment = max(frame step) - 1
    max_consec = np.zeros(n_seg, dtype=np.int64)
    if v.any():
        idx = ranges_to_indices(gs[v], (ge - gs)[v])
        owner = np.repeat(np.flatnonzero(v), (ge - gs)[v])
        mx = _group_reduce(dg[idx].astype(np.float64), owner, n_seg, "max", 0.0)
        max_consec = np.maximum(mx - 1.0, 0.0).astype(np.int64)

    # local gap density within the segment, over the shared occupancy mask
    seg_mask_start = np.zeros(n_seg, dtype=np.int64)
    seg_mask_len = np.zeros(n_seg, dtype=np.int64)
    seg_mask_start[valid] = (
        mask_off[seg_track_code[valid]]
        + (seg_first_frame_obs[valid] - f_first[seg_track_code[valid]]).astype(np.int64)
    )
    seg_mask_len[valid] = expected[valid].astype(np.int64)
    win = window_metrics(seg_mask_start, seg_mask_len, csum, W, bad_threshold, n_seg)
    win["local_gap_evaluable"] = win["local_gap_evaluable"] & valid

    res = dict(
        seg_index_valid=valid,
        seg_first_frame_obs=seg_first_frame_obs,
        seg_last_frame_obs=seg_last_frame_obs,
        seg_expected_frames=expected,
        seg_missing_frames=missing,
        seg_gap_fraction=gap_frac,
        seg_max_consec_missing=max_consec,
        seg_max_step_s=np.where(valid, (max_consec + 1) * float(frame_interval_s), np.nan),
        seg_n_valid_pairs=n_pairs,
        seg_n_valid_triplets=n_tri,
    )
    for k, val in win.items():
        res["seg_" + k] = val
    return res
