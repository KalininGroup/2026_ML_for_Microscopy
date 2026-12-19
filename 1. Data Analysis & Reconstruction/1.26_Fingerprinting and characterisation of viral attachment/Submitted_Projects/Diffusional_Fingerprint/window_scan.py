"""
Window-size sensitivity: does any condition effect survive the choice of W?

    python window_scan.py

W (the fixed number of localisations every track is cut to) is a single analysis
choice that the whole fingerprint rests on, and it is not neutral: a track is kept
only if it has at least W points, so raising W silently selects for long tracks --
exactly the quantity that is confounded with condition (Result 1). Small W keeps
nearly every track but gives each one few intervals; large W gives precise
per-track descriptors for a shrinking, increasingly self-selected subset.

This script runs the whole comparison layer across a grid of W and asks, for each
contrast and descriptor:

  * does the per-day sign agree across days at this W (`same_sign`),
  * does the sign of the effect agree across every W (`sign_stable`),
  * how big is the effect in well-to-well SD, as a function of W.

A result that only appears at one W is an artifact of that choice. Writes
out/window_scan.csv, out/window_retention.csv, out/window_verdict.csv and
out/fig8_window_sensitivity.png.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import analyze  # noqa: E402
import figures  # noqa: E402
import sarsfp  # noqa: E402

warnings.filterwarnings("ignore")
OUT = HERE / "out"
OUT.mkdir(exist_ok=True)

WINDOWS = (15, 20, 30, 40, 60, 80, 100, 150)
CALU = "Calu-3"
FEATS = (analyze.OCC_FEATS + analyze.COORD_FEATS +
         ["switch_rate_pooled_s", "frac_multistate"])

# (label, condition a, condition b, restrict-to-cell-line or None, by-columns)
CONTRASTS = [
    ("Omicron vs Wuhan (Calu-3)", f"{CALU} / Omicron BA.1", f"{CALU} / Wuhan",
     CALU, ("experiment",)),
    ("NL63 active vs inactive (Calu-3)", f"{CALU} / NL63 active",
     f"{CALU} / NL63 inactive", CALU, ("experiment",)),
    ("NL63 active vs inactive (LLC)", "LLC / NL63 active", "LLC / NL63 inactive",
     "LLC", ("experiment",)),
    ("LLC vs Calu-3 (Wuhan)", "LLC / Wuhan", f"{CALU} / Wuhan", None, ("variant",)),
]


def retention() -> pd.DataFrame:
    """How many tracks each window keeps, per condition.

    The selection is the cost of the fixed window: a track enters only if it has at
    least W segmented points, and median track length differs between conditions.
    """
    d = sarsfp.load()
    tr = d.tracks.copy()
    tr["condition"] = sarsfp.condition_label(tr)
    npts = sarsfp.make_runs(d.segments).groupby("track_id")["end_idx"].max()
    tr = tr.merge(npts.rename("n_seg_points"), left_on="track_id", right_index=True,
                  how="inner")
    rows = []
    for cond, g in tr.groupby("condition"):
        n_all = len(g)
        for w in WINDOWS:
            kept = int((g["n_seg_points"] >= w).sum())
            rows.append(dict(condition=cond, window=w, n_tracks_all=n_all,
                             n_tracks_kept=kept, frac_kept=kept / n_all if n_all else np.nan,
                             median_len=float(g["n_seg_points"].median())))
    return pd.DataFrame(rows).sort_values(["condition", "window"])


def scan() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Every contrast and the reproducibility screen, at every window."""
    con_rows, rep_rows = [], []
    for w in WINDOWS:
        f = HERE / "data" / f"spotfp_W{w}.parquet"
        if not f.exists():
            print(f"  W={w}: no {f.name}, skipping (run build_windows.py)")
            continue
        m, tr = analyze.track_table(w)
        wt = analyze.well_table(m, tr)
        print(f"  W={w:<4} {len(m):>6,} tracks  {wt['well_id'].nunique()} wells", flush=True)

        rep = analyze.reproducibility(wt, FEATS)
        rep.insert(0, "window", w)
        rep_rows.append(rep)

        for label, a, b, cell, by in CONTRASTS:
            sub = wt if cell is None else wt[wt["cell_line"] == cell]
            c = analyze.paired_contrast(sub, FEATS, a, b, by=by)
            if c.empty:
                continue
            c.insert(0, "contrast", label)
            c.insert(0, "window", w)
            con_rows.append(c)
    return (pd.concat(con_rows, ignore_index=True),
            pd.concat(rep_rows, ignore_index=True))


def verdict(con: pd.DataFrame) -> pd.DataFrame:
    """Per contrast and descriptor: how stable is the result over the W grid?

    `sign_stable` -- the effect points the same way at every window.
    `frac_same_sign_days` -- share of windows where the two days also agree.
    `n_windows_over_1sd` -- windows where the effect exceeds one well-to-well SD.
    A descriptor is only worth reporting if all three hold up.
    """
    rows = []
    for (label, feat), g in con.groupby(["contrast", "feature"]):
        g = g.dropna(subset=["mean_diff"])
        if g.empty:
            continue
        signs = set(np.sign(g["mean_diff"].to_numpy()))
        rows.append(dict(
            contrast=label, feature=feat, n_windows=len(g),
            sign_stable=bool(len(signs - {0.0}) == 1),
            frac_same_sign_days=float(g["same_sign"].mean()),
            n_windows_over_1sd=int((g["diff_over_noise"] > 1).sum()),
            median_effect_sd=float(g["diff_over_noise"].median()),
            min_effect_sd=float(g["diff_over_noise"].min()),
            max_effect_sd=float(g["diff_over_noise"].max()),
        ))
    v = pd.DataFrame(rows)
    v["robust"] = (v.sign_stable & (v.frac_same_sign_days == 1.0) &
                   (v.n_windows_over_1sd == v.n_windows))
    return v.sort_values(["contrast", "median_effect_sd"], ascending=[True, False])


def main():
    print("retention ...")
    ret = retention()
    ret.to_csv(OUT / "window_retention.csv", index=False)

    print("scanning windows ...")
    con, rep = scan()
    con.to_csv(OUT / "window_scan.csv", index=False)
    rep.to_csv(OUT / "window_reproducibility.csv", index=False)

    ver = verdict(con)
    ver.to_csv(OUT / "window_verdict.csv", index=False)

    print("figure ...")
    figures.fig_window_sensitivity(ret, con, ver, OUT / "fig8_window_sensitivity.png")

    n_rob = int(ver["robust"].sum())
    print(f"\ndescriptors robust to W across every check: {n_rob} / {len(ver)}")
    if n_rob:
        print(ver[ver.robust][["contrast", "feature", "median_effect_sd"]]
              .to_string(index=False))
    print(f"done -> {OUT}")
    return ret, con, ver


if __name__ == "__main__":
    main()
