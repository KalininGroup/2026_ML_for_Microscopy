"""Motion-state RUNS built from the existing DC-MSS segment table.

Nothing is refitted or re-segmented.  Consecutive segments with the same state
are merged into one run; run times are track-relative and follow the existing
gap-aware convention (duration = (end_frame - start_frame) * frame interval, so
missing frames inside a segment are spanned, not removed).  A segment boundary
is a transition only; w1 verifies that every boundary lies on a shared observed
frame, i.e. no transition crosses unobserved frames.

"Mobile" (primary) = {free, directed}.  "Restricted" = {immobile, confined}.
Broad non-immobile = {confined, free, directed} (sensitivity only).
Mobility score used for increasing/decreasing: immobile 0 < confined 1 <
free = directed 2.  Runs are observation episodes, not binding lifetimes.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

SEG_PATH = r"C:\PROJECT_ROOT\cleaned_data\datasets\all\segments.parquet"
STATES = ["immobile", "confined", "free", "directed"]
MOB = ("free", "directed")
RESTRICTED = ("immobile", "confined")
MOBILITY = {"immobile": 0, "confined": 1, "free": 2, "directed": 2}

MOTIFS = {   # name -> (initial state of the motif, description)
    "F>C": ("free", "free -> confined"),
    "C>I": ("confined", "confined -> immobile"),
    "I>C": ("immobile", "immobile -> confined"),
    "I>F": ("immobile", "immobile -> free"),
    "F>C>F": ("free", "free -> confined -> free"),
    "F>I>F": ("free", "free -> immobile -> free"),
    "I>mob>I": ("immobile", "immobile -> mobile{free,directed} -> immobile"),
    "F>C>I": ("free", "free -> confined -> immobile"),
    "C>D>C": ("confined", "confined -> directed -> confined"),
    "I>nonI>I": ("immobile", "immobile -> {confined,free,directed} -> immobile (broad)"),
}


def load_segments(track_ids) -> pd.DataFrame:
    cols = ["track_id", "movie_id", "seg_idx", "class_dcmss", "class_final", "start_frame",
            "end_frame", "frame_interval_s", "center_x", "center_y", "n_points",
            "seg_missing_frames", "seg_first_frame_obs", "seg_last_frame_obs"]
    seg = pd.read_parquet(SEG_PATH, columns=cols)
    seg = seg[seg.track_id.isin(track_ids)].sort_values(["track_id", "seg_idx"]).reset_index(drop=True)
    first = seg.groupby("track_id").start_frame.transform("min")
    seg["t0"] = (seg.start_frame - first) * seg.frame_interval_s
    seg["t1"] = (seg.end_frame - first) * seg.frame_interval_s
    return seg


def boundary_check(seg: pd.DataFrame) -> dict:
    g = seg.groupby("track_id")
    gap = g.seg_first_frame_obs.shift(-1) - seg.seg_last_frame_obs
    contiguous = g.start_frame.shift(-1) - seg.end_frame
    return {"n_boundaries": int(gap.notna().sum()),
            "n_boundaries_with_unobserved_frames": int((gap.dropna() != 0).sum()),
            "n_boundaries_noncontiguous": int((contiguous.dropna() != 0).sum()),
            "share_segments_with_missing_frames": float((seg.seg_missing_frames > 0).mean())}


def clip_window(seg: pd.DataFrame, W: float, min_overlap: float = 0.1) -> pd.DataFrame:
    """First W seconds of tracks lasting >= W s (no re-segmentation, no interpolation)."""
    dur = seg.groupby("track_id").t1.transform("max")
    s = seg[(dur >= W) & (seg.t0 < W)].copy()
    s["t1"] = np.minimum(s.t1, W)
    return s[((s.t1 - s.t0) >= min_overlap) | (s.seg_idx == 0)]


def make_runs(seg: pd.DataFrame, state_col: str) -> pd.DataFrame:
    s = seg[state_col]
    tid = seg.track_id
    prev = s.groupby(tid).shift(1)
    new = prev.isna() | (s != prev)
    run = new.groupby(tid).cumsum()
    g = seg.assign(state=s, run=run).groupby(["track_id", "run"], sort=True)
    runs = g.agg(state=("state", "first"), t0=("t0", "min"), t1=("t1", "max"),
                 n_seg=("t0", "size"), movie_id=("movie_id", "first")).reset_index()
    runs["dur"] = runs.t1 - runs.t0
    gr = runs.groupby("track_id")
    runs["ri"] = gr.cumcount()
    runs["prev"] = gr.state.shift(1)
    runs["next"] = gr.state.shift(-1)
    runs["is_first"] = runs.prev.isna()
    runs["is_last"] = runs.next.isna()
    return runs


def track_table(runs: pd.DataFrame) -> pd.DataFrame:
    st, pv, nx = runs.state, runs.prev, runs.next
    ism = st.isin(MOB)
    isr = st.isin(RESTRICTED)
    f = pd.DataFrame({
        "F>C": (pv == "free") & (st == "confined"),
        "C>I": (pv == "confined") & (st == "immobile"),
        "I>C": (pv == "immobile") & (st == "confined"),
        "I>F": (pv == "immobile") & (st == "free"),
        "F>C>F": (pv == "free") & (st == "confined") & (nx == "free"),
        "F>I>F": (pv == "free") & (st == "immobile") & (nx == "free"),
        "I>mob>I": (pv == "immobile") & ism & (nx == "immobile"),
        "F>C>I": (pv == "free") & (st == "confined") & (nx == "immobile"),
        "C>D>C": (pv == "confined") & (st == "directed") & (nx == "confined"),
        "I>nonI>I": (pv == "immobile") & (st != "immobile") & (nx == "immobile"),
    })
    T = f.groupby(runs.track_id).any()
    gr = runs.groupby("track_id")
    T["n_runs"] = gr.size()
    T["multistate"] = T.n_runs >= 2
    T["first_state"] = gr.state.first()
    T["last_state"] = gr.state.last()
    sc = runs.state.map(MOBILITY)
    d = sc.groupby(runs.track_id).last() - sc.groupby(runs.track_id).first()
    T["trend"] = np.where(d > 0, "increase", np.where(d < 0, "decrease", "same"))
    onset = isr & pv.isin(MOB)                              # mobile -> restricted observed
    fo = runs.ri.where(onset).groupby(runs.track_id).min()
    lm = runs.ri.where(ism).groupby(runs.track_id).max()
    T["onset"] = fo.reindex(T.index).notna()
    T["restored"] = T.onset & (lm.reindex(T.index) > fo.reindex(T.index))
    T["persist"] = T.onset & ~T.restored
    T["start_restricted"] = T.first_state.isin(RESTRICTED)
    T["released"] = T.start_restricted & lm.reindex(T.index).notna()
    T["d_first_run"] = runs[runs.ri == 0].set_index("track_id").dur
    T["track_end"] = gr.t1.max()
    return T


def transitions(runs: pd.DataFrame) -> pd.DataFrame:
    r = runs[runs.prev.notna()]
    return pd.DataFrame({"track_id": r.track_id.to_numpy(), "frm": r.prev.to_numpy(),
                         "to": r.state.to_numpy()})
