"""Does surface behaviour change with time on the surface?

Window 1 vs 2 vs 3 of the SAME tracks. Every track with at least 3W segmented
points contributes one fingerprint per window position:

    window 1 = points    1 .. W
    window 2 = points  W+1 .. 2W
    window 3 = points 2W+1 .. 3W

This is a PAIRED within-track design, so it carries no track-length confound:
each track appears in all three windows with equal weight. It is the one
question the fixed-window pipeline cannot answer, and it uses exactly the
localisations the main analysis discards.

Everything is computed inside one (experiment x condition) cell -- never across
imaging days and never across virus conditions -- and reported in the same
unit as the rest of the deck: within-day well-to-well SD.

    python window_position.py [W]           # default W = 40

Writes out/winpos_track.parquet, out/winpos_well.csv, out/winpos_shift.csv
and out/fig11_window_position.png.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sarsfp  # noqa: E402
import spotfp  # noqa: E402

ROOT = HERE.parent                      # the dataset folder
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

W = int(sys.argv[1]) if len(sys.argv) > 1 else 40
NWIN = 3
STATES = sarsfp.STATES

# descriptors reported; the coordinate ones are genuinely window-local
COORD = ["log_msd1", "log_Rg", "alpha", "straightness", "turn_meancos",
         "nongauss", "asphericity", "msd_ratio_8_1"]
DCMSS = [f"occ_{s}" for s in STATES] + ["switch_rate_s"]
FEATS = COORD + DCMSS


# ------------------------------------------------------------------ DC-MSS branch
def runs_in_window(runs: pd.DataFrame, k: int, w: int) -> pd.DataFrame:
    """Clip runs to the point range of window k (1-based, inclusive)."""
    lo, hi = (k - 1) * w + 1, k * w
    r = runs[(runs["end_idx"] >= lo) & (runs["start_idx"] <= hi)].copy()
    r["start_idx"] = r["start_idx"].clip(lower=lo)
    r["end_idx"] = r["end_idx"].clip(upper=hi)
    r["n_points"] = r["end_idx"] - r["start_idx"] + 1
    r["n_intervals"] = r["end_idx"] - r["start_idx"]
    r = r[r["n_intervals"] > 0].copy()
    r["duration_s"] = r["n_intervals"] * r["frame_interval_s"]
    return r


def dcmss_fingerprint(r: pd.DataFrame) -> pd.DataFrame:
    """Occupancy + switch rate per track, inside one window."""
    cl = r[r["state"].isin(STATES)]
    occ = cl.pivot_table(index="track_id", columns="state", values="n_intervals",
                         aggfunc="sum", fill_value=0).reindex(columns=STATES,
                                                              fill_value=0)
    occ = occ.div(occ.sum(axis=1).replace(0, np.nan), axis=0).add_prefix("occ_")
    g = cl.groupby("track_id")
    out = pd.DataFrame({"n_runs": g.size(), "seg_time_s": g["duration_s"].sum()})
    out["switch_rate_s"] = (out["n_runs"] - 1) / out["seg_time_s"].replace(0, np.nan)
    return out.join(occ)


# ------------------------------------------------------------- coordinate branch
def coord_fingerprint(sp: pd.DataFrame, dt: float, k: int, w: int,
                      keep: set) -> pd.DataFrame | None:
    """spotfp descriptors on points (k-1)*w+1 .. k*w of each track."""
    lo, hi = (k - 1) * w + 1, k * w
    sp = sp[sp["track_id"].isin(keep)]
    if sp.empty:
        return None
    sp = sp.sort_values(["track_id", "frame"])
    rank = sp.groupby("track_id", sort=False).cumcount() + 1
    sl = sp[(rank >= lo) & (rank <= hi)]
    g = sl.groupby("track_id", sort=False)
    n = g.size()
    full = n[n == w].index                       # only complete windows
    if len(full) == 0:
        return None
    sl = sl[sl["track_id"].isin(full)]
    g = sl.groupby("track_id", sort=False)

    off = (sl["frame"] - g["frame"].transform("min")).to_numpy()
    span = int(min(off.max() + 1, w * 3))
    ok = off < span
    codes, tracks = pd.factorize(sl["track_id"], sort=False)
    X = np.full((len(tracks), span), np.nan)
    Y = np.full((len(tracks), span), np.nan)
    X[codes[ok], off[ok]] = sl["x"].to_numpy()[ok]
    Y[codes[ok], off[ok]] = sl["y"].to_numpy()[ok]

    msd, cnt = spotfp._msd(X, Y, spotfp.MAX_LAG)
    alpha = spotfp._fit_alpha(msd)
    Rg, asph, straight, meancos, ngp, m2, _ = spotfp._shape_and_steps(X, Y)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = msd[:, min(7, spotfp.MAX_LAG - 1)] / msd[:, 0]
    return pd.DataFrame({
        "track_id": tracks, "msd1_um2": msd[:, 0], "msd_ratio_8_1": ratio,
        "alpha": alpha, "Rg_um": Rg, "asphericity": asph,
        "straightness": straight, "turn_meancos": meancos, "nongauss": ngp,
    })


# ------------------------------------------------------------------------- build
def build() -> pd.DataFrame:
    d = sarsfp.load(ROOT)
    runs = sarsfp.make_runs(d.segments)
    npts = runs.groupby("track_id")["end_idx"].max()
    long_ids = set(npts[npts >= NWIN * W].index)
    runs = runs[runs["track_id"].isin(long_ids)]
    print(f"W={W}: {len(long_ids):,} tracks with >= {NWIN * W} segmented points")

    # --- DC-MSS, all windows at once
    dc = []
    for k in range(1, NWIN + 1):
        f = dcmss_fingerprint(runs_in_window(runs, k, W))
        f["win"] = k
        dc.append(f.reset_index())
    dc = pd.concat(dc, ignore_index=True)

    # --- coordinates, one pass over the spot files
    movies = pd.read_csv(ROOT / "metadata" / "movies.csv")
    movies = movies[movies["qc_pass"]]
    folders = pd.read_csv(ROOT / "metadata" / "wells.csv").set_index("well_id")["folder"]
    co = []
    for i, m in enumerate(movies.itertuples(), 1):
        p = ROOT / "wells" / folders[m.well_id] / "spots" / f"{m.movie_id}.parquet"
        sp = pd.read_parquet(p, columns=["track_id", "frame", "x", "y"])
        for k in range(1, NWIN + 1):
            r = coord_fingerprint(sp, float(m.frame_interval_s), k, W, long_ids)
            if r is not None:
                r["win"] = k
                co.append(r)
        if i % 50 == 0:
            print(f"  {i}/{len(movies)} movies", flush=True)
    co = pd.concat(co, ignore_index=True)

    t = dc.merge(co, on=["track_id", "win"], how="inner")
    with np.errstate(divide="ignore", invalid="ignore"):
        t["log_msd1"] = np.log10(t["msd1_um2"].where(t["msd1_um2"] > 0))
        t["log_Rg"] = np.log10(t["Rg_um"].where(t["Rg_um"] > 0))

    lab = d.tracks.set_index("track_id")[["well_id", "experiment", "replicate",
                                          "cell_line", "variant", "virus_state"]]
    t = t.join(lab, on="track_id")
    t["condition"] = sarsfp.condition_label(t)
    return t


# ---------------------------------------------------------------------- compare
def paired(t: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Paired window-to-window shift, per well, then per (day x condition).

    Only tracks present in all three windows are used, so every comparison is
    within-track. The yardstick is the between-well SD of the window-1 value
    inside the same (day x condition) cell -- the same unit as the rest of the
    deck.
    """
    full = t.groupby("track_id")["win"].transform("nunique") == NWIN
    t = t[full].copy()

    piv = t.pivot_table(index=["track_id", "well_id", "experiment", "condition"],
                        columns="win", values=FEATS)
    rows = []
    for f in FEATS:
        for k in (2, 3):
            s = (piv[(f, k)] - piv[(f, 1)]).rename("shift").reset_index()
            s["feature"], s["win"] = f, k
            rows.append(s)
    per_track = pd.concat(rows, ignore_index=True)

    well = (per_track.groupby(["experiment", "condition", "well_id", "feature", "win"])
            ["shift"].median().reset_index())
    w1 = (t[t.win == 1].groupby(["experiment", "condition", "well_id"])[FEATS]
          .median().stack().rename("w1").reset_index())
    w1.columns = ["experiment", "condition", "well_id", "feature", "w1"]
    well = well.merge(w1, on=["experiment", "condition", "well_id", "feature"])

    out = []
    for (exp, cond, feat, k), g in well.groupby(["experiment", "condition",
                                                 "feature", "win"]):
        noise = g["w1"].std(ddof=1)          # between-well SD in this cell
        shift = g["shift"].mean()
        out.append(dict(experiment=exp, condition=cond, feature=feat, win=k,
                        n_wells=len(g), n_tracks=int(
                            per_track[(per_track.experiment == exp) &
                                      (per_track.condition == cond) &
                                      (per_track.feature == feat) &
                                      (per_track.win == k)].shape[0]),
                        shift=shift, well_sd=noise,
                        shift_over_sd=abs(shift) / noise if noise else np.nan,
                        same_sign_all_wells=bool(
                            len(set(np.sign(g["shift"].dropna()))) == 1)))
    return per_track, pd.DataFrame(out)


def main():
    t = build()
    t.to_parquet(OUT / "winpos_track.parquet")
    per_track, shift = paired(t)
    shift.to_csv(OUT / "winpos_shift.csv", index=False)

    well = (t.groupby(["experiment", "condition", "well_id", "win"])[FEATS]
            .median().reset_index())
    well.to_csv(OUT / "winpos_well.csv", index=False)

    print("\n=== median paired shift (window k minus window 1), in within-cell "
          "well SD ===")
    summ = (shift.groupby(["feature", "win"])
            .agg(med_shift=("shift", "median"),
                 med_over_sd=("shift_over_sd", "median"),
                 cells_same_sign=("shift", lambda s: int(
                     len(set(np.sign(s.dropna()))) == 1)),
                 n_cells=("shift", "size"))
            .reset_index().sort_values("med_over_sd", ascending=False))
    print(summ.to_string(index=False))
    return t, shift, summ


if __name__ == "__main__":
    main()
