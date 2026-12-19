"""Inventory of the challenge 2.11 dataset: structure, counts and consistency checks.

    scripts/py scripts/inspect_dataset.py                 # print Markdown to stdout
    scripts/py scripts/inspect_dataset.py -o docs/_inventory.md

Read-only. Every number it prints comes from the files; nothing is modelled except the raw,
clearly labelled per-bond displacement statistics of examples_bonds/ (section 5), which are
descriptive and not noise-corrected.
"""

from __future__ import annotations

import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import bondkin  # noqa: E402
from bondkin import DATA_ROOT, SETS, TRACK_COLUMNS, load_conditions, load_movies, load_tracks  # noqa: E402

FIELD_UM = 100.0
EDGE_UM = 2.0  # a track ending within this distance of the field border may have left the field


def table(df: pd.DataFrame, index: bool = False) -> None:
    try:
        print(df.to_markdown(index=index))
    except ImportError:  # tabulate missing
        print("```")
        print(df.to_string(index=index))
        print("```")
    print()


def per_movie_summary(subset: str, movies: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for m in movies.itertuples(index=False):
        t = load_tracks(subset, m.movie_id)
        cols_ok = tuple(c for c in TRACK_COLUMNS if c in t.columns) == TRACK_COLUMNS
        extra = sorted(set(t.columns) - set(TRACK_COLUMNS))
        g = t.groupby("track_id", sort=False)
        first = g["frame"].min()
        last = g["frame"].max()
        n = g.size()
        span = last - first + 1
        gaps = int((span != n).sum())  # tracks with missing frames inside
        dup = int(t.duplicated(["track_id", "frame"]).sum())
        dt_obs = np.nan
        if len(t) > 1:
            d = t.groupby("track_id")["t_s"].diff() / t.groupby("track_id")["frame"].diff()
            dt_obs = float(np.nanmedian(d))
        t_vs_frame = float(np.nanmax(np.abs(t["t_s"] - t["frame"] * m.dt_s))) if len(t) else np.nan
        end_xy = t.loc[g["frame"].idxmax(), ["x_um", "y_um"]].to_numpy()
        near_edge = np.mean((end_xy < EDGE_UM).any(axis=1) | (end_xy > FIELD_UM - EDGE_UM).any(axis=1))
        rows.append({
            "movie_id": m.movie_id,
            "condition_id": getattr(m, "condition_id", None),
            "dt_s": m.dt_s,
            "n_frames": m.n_frames,
            "label_fraction": m.label_fraction,
            "n_tracks_csv": m.n_tracks,
            "n_tracks": int(t["track_id"].nunique()),
            "positions": len(t),
            "cols_ok": cols_ok,
            "extra_cols": ",".join(extra),
            "nan_cells": int(t[list(TRACK_COLUMNS)].isna().sum().sum()),
            "dup_rows": dup,
            "dt_obs_s": dt_obs,
            "max|t-frame*dt|_s": t_vs_frame,
            "frame_min": int(t["frame"].min()),
            "frame_max": int(t["frame"].max()),
            "len_min": int(n.min()),
            "len_med": float(n.median()),
            "len_max": int(n.max()),
            "start_f0_%": 100 * float((first == 0).mean()),
            "end_last_%": 100 * float((last == m.n_frames - 1).mean()),
            "tracks_w_gaps": gaps,
            "x_range": f"{t['x_um'].min():.1f}–{t['x_um'].max():.1f}",
            "y_range": f"{t['y_um'].min():.1f}–{t['y_um'].max():.1f}",
            "end_near_edge_%": 100 * float(near_edge),
        })
    return pd.DataFrame(rows)


def bond_examples(movies: pd.DataFrame, conditions: pd.DataFrame) -> None:
    print("## 5. examples_bonds: the ground-truth bond counts\n")
    for m in movies.itertuples(index=False):
        t = load_tracks("examples_bonds", m.movie_id)
        n_max = int(conditions.loc[m.condition_id, "max_multivalency"])
        g = t.groupby("track_id", sort=False)
        firsts = g.head(1)
        lasts = g.tail(1)
        started_late = firsts["frame"] > 0
        ended_early = lasts["frame"] < m.n_frames - 1
        steps = g["bonds"].diff().dropna()
        print(f"### {m.movie_id} (condition {m.condition_id}, N = {n_max}, dt = {m.dt_s} s)\n")
        print(f"- bonds range: {int(t['bonds'].min())}–{int(t['bonds'].max())}; "
              f"positions per bond value:")
        vc = t["bonds"].value_counts().sort_index()
        table(pd.DataFrame({"bonds": vc.index, "positions": vc.values,
                            "share_%": np.round(100 * vc.values / vc.sum(), 2)}))
        sv = steps.value_counts().sort_index()
        print(f"- frame-to-frame change of bonds within a track: "
              + ", ".join(f"{int(k):+d}: {v}" for k, v in sv.items()))
        print(f"- tracks starting after frame 0: {int(started_late.sum())} of {len(firsts)}; "
              f"of those, first bonds = 1 in {int((firsts.loc[started_late, 'bonds'] == 1).sum())}")
        print(f"- tracks starting at frame 0: {int((~started_late).sum())}; their first bonds: "
              f"{firsts.loc[~started_late, 'bonds'].value_counts().sort_index().to_dict()}")
        print(f"- tracks ending before the last frame: {int(ended_early.sum())}; of those, "
              f"last bonds = 1 in {int((lasts.loc[ended_early, 'bonds'] == 1).sum())}")
        print(f"- tracks ending at the last frame: {int((~ended_early).sum())}\n")

        # Raw per-frame displacement statistics by bond count (descriptive, not noise-corrected).
        t = t.copy()
        t["dx"] = g["x_um"].diff()
        t["dy"] = g["y_um"].diff()
        t["df"] = g["frame"].diff()
        t["prev_bonds"] = g["bonds"].shift()
        same = (t["df"] == 1) & (t["prev_bonds"] == t["bonds"])
        s = t[same]
        s = s.assign(dx_next=s.groupby("track_id")["dx"].shift(-1),
                     dy_next=s.groupby("track_id")["dy"].shift(-1))
        rows = []
        for k, sk in s.groupby("bonds"):
            var = 0.5 * (np.nanvar(sk["dx"]) + np.nanvar(sk["dy"]))
            cov = 0.5 * (np.nanmean(sk["dx"] * sk["dx_next"]) + np.nanmean(sk["dy"] * sk["dy_next"]))
            rows.append({"bonds": int(k), "steps": len(sk),
                         "var_step_um2 (per axis)": var,
                         "lag1_cov_um2": cov,
                         "D_naive_um2_s = var/(2dt)": var / (2 * m.dt_s),
                         "D_cve_um2_s = (var+2cov)/(2dt)": (var + 2 * cov) / (2 * m.dt_s)})
        r = pd.DataFrame(rows)
        if len(r):
            r["D_cve x bonds"] = r["D_cve_um2_s = (var+2cov)/(2dt)"] * r["bonds"]
        print("Per-frame displacements with the bond count unchanged over the step "
              "(raw; `D_cve` uses the lag-1 covariance to remove white positional noise):\n")
        table(r.round(4))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("-o", "--output", type=Path, help="write Markdown here instead of stdout")
    args = ap.parse_args()

    buf = io.StringIO()
    with redirect_stdout(buf):
        print("# Dataset inventory — challenge 2.11 (generated)\n")
        print(f"Generated by `scripts/inspect_dataset.py` (bondkin {bondkin.__version__}) from "
              f"`{DATA_ROOT.relative_to(bondkin.REPO_ROOT) if DATA_ROOT.is_relative_to(bondkin.REPO_ROOT) else DATA_ROOT}`. "
              "Do not edit by hand; the verified facts live in `docs/02-dataset.md`.\n")

        print("## 1. Files\n")
        rows = []
        for p in sorted(DATA_ROOT.rglob("*")):
            if p.is_file() and p.suffix != ".parquet":
                rows.append({"file": str(p.relative_to(DATA_ROOT)), "bytes": p.stat().st_size})
        for s in SETS:
            pq = sorted((DATA_ROOT / s / "tracks").glob("*.parquet"))
            rows.append({"file": f"{s}/tracks/*.parquet ({len(pq)} files)",
                         "bytes": sum(p.stat().st_size for p in pq)})
        table(pd.DataFrame(rows))

        conditions = load_conditions()
        print("## 2. conditions.csv\n")
        table(conditions.reset_index())

        print("## 3. Movies per set\n")
        allm = []
        for s in SETS:
            mv = load_movies(s, with_conditions=False)
            allm.append(mv)
            ids = set(mv["movie_id"])
            files = {p.stem for p in (DATA_ROOT / s / "tracks").glob("*.parquet")}
            print(f"- **{s}**: {len(mv)} movies; tracks files {len(files)}; "
                  f"movies without a file {sorted(ids - files)}; files without a movie {sorted(files - ids)}")
        allm = pd.concat(allm, ignore_index=True)
        dup = allm[allm.duplicated("movie_id", keep=False)]
        print(f"- movie_id shared between sets: {sorted(dup['movie_id'].unique()) or 'none'}\n")
        data = load_movies("data", with_conditions=False)
        print("Movies per condition in `data/`:\n")
        table(data.groupby("condition_id").agg(movies=("movie_id", "size"),
                                               tracks=("n_tracks", "sum"),
                                               label_fraction_min=("label_fraction", "min"),
                                               label_fraction_max=("label_fraction", "max"),
                                               dt_s=("dt_s", "first")).reset_index())
        test = load_movies("test", with_conditions=False)
        print("Test movies by frame time (no condition_id):\n")
        table(test.groupby("dt_s").agg(movies=("movie_id", "size"), tracks=("n_tracks", "sum")).reset_index())

        print("## 4. Per-movie track statistics\n")
        print(f"`start_f0_%`: tracks that start at frame 0 (possible "
              f"left censoring). `end_last_%`: tracks still present at the last frame (right "
              f"censored). `end_near_edge_%`: tracks whose last position is within {EDGE_UM} µm of "
              f"the {FIELD_UM:.0f} µm field border.\n")
        summaries = {}
        for s in SETS:
            mv = load_movies(s, with_conditions=False)
            summ = per_movie_summary(s, mv)
            summaries[s] = summ
            print(f"### {s}\n")
            table(summ)
            mism = summ[summ["n_tracks"] != summ["n_tracks_csv"]]
            print(f"- n_tracks in movies.csv vs files: {len(mism)} mismatching movies; "
                  f"{int(summ['positions'].sum())} positions, {int(summ['n_tracks'].sum())} tracks in total\n")

        bond_examples(load_movies("examples_bonds", with_conditions=False), conditions)

        print("## 6. examples_kinetics/kinetics.csv\n")
        table(bondkin.load_kinetics_truth())

    text = buf.getvalue()
    if args.output:
        args.output.write_text(text)
        print(f"wrote {args.output}")
    else:
        print(text)


if __name__ == "__main__":
    main()
