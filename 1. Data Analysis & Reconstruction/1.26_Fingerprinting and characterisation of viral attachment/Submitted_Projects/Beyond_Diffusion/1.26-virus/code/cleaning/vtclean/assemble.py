"""All-vs-Land segmentation comparison, dataset assembly and spot export."""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .spotpass import _movie_file_map

# Physical descriptors compared between the All and Land segmentations.
LAND_CMP_FLOAT = ["D", "conf_radius", "mss_slope", "duration_s", "start_time_s",
                  "center_x", "center_y"] + \
                 [f"gen_D_moment{i}" for i in range(7)] + \
                 [f"scaling_power_moment{i}" for i in range(7)]
LAND_CMP_EXACT = ["start_idx", "end_idx", "n_points", "start_frame", "end_frame",
                  "class_final", "class_dcmss"]


def _close(a: pd.Series, b: pd.Series, rtol: float, atol: float) -> pd.Series:
    """Float comparison treating NaN == NaN as equal."""
    av, bv = a.to_numpy(dtype="float64"), b.to_numpy(dtype="float64")
    both_nan = np.isnan(av) & np.isnan(bv)
    return pd.Series(both_nan | np.isclose(av, bv, rtol=rtol, atol=atol,
                                           equal_nan=False), index=a.index)


def compare_all_vs_land(cfg, segs: pd.DataFrame, tracks: pd.DataFrame) -> pd.DataFrame:
    """Per-landing-track comparison of the 'All' and 'Land' segmentations."""
    land_ids = tracks.loc[tracks["in_land_analysis"].astype(bool), "track_id"]
    a = segs[(segs["analysis"] == "All") & segs["track_id"].isin(land_ids)]
    l = segs[(segs["analysis"] == "Land") & segs["track_id"].isin(land_ids)]

    out = pd.DataFrame({"track_id": land_ids.to_numpy()}).set_index("track_id")
    out["n_seg_all"] = a.groupby("track_id").size().reindex(out.index).fillna(0).astype(int)
    out["n_seg_land"] = l.groupby("track_id").size().reindex(out.index).fillna(0).astype(int)
    out["has_all"] = out["n_seg_all"] > 0
    out["has_land"] = out["n_seg_land"] > 0
    out["same_n_segments"] = out["n_seg_all"] == out["n_seg_land"]

    key = ["track_id", "seg_idx"]
    m = a[key + LAND_CMP_EXACT + LAND_CMP_FLOAT].merge(
        l[key + LAND_CMP_EXACT + LAND_CMP_FLOAT], on=key, how="inner",
        suffixes=("_all", "_land"))

    diff_cols = {}
    for c in LAND_CMP_EXACT:
        x, y = m[f"{c}_all"], m[f"{c}_land"]
        if x.dtype.kind in "biufc":
            eq = _close(x, y, 0.0, 0.0)
        else:
            eq = (x == y) | (x.isna() & y.isna())
        diff_cols[c] = ~eq
    for c in LAND_CMP_FLOAT:
        diff_cols[c] = ~_close(m[f"{c}_all"], m[f"{c}_land"],
                               cfg.all_vs_land_rtol, cfg.all_vs_land_atol)
    D = pd.DataFrame(diff_cols)
    D["track_id"] = m["track_id"].to_numpy()

    per_track = D.groupby("track_id").any()
    for c in LAND_CMP_EXACT + LAND_CMP_FLOAT:
        out[f"differs_{c}"] = per_track[c].reindex(out.index).fillna(False)

    cmp_cols = [f"differs_{c}" for c in LAND_CMP_EXACT + LAND_CMP_FLOAT]
    out["any_difference"] = (~out["same_n_segments"]) | out[cmp_cols].any(axis=1)
    out["identical"] = out["has_all"] & out["has_land"] & ~out["any_difference"]

    # Unclassified fraction under each segmentation (point-interval weighted)
    def unc_frac(d):
        d = d.assign(w=(d["n_points"] - 1).clip(lower=0))
        d["wu"] = d["w"].where(d["class_final"] == "unclassified", 0)
        g = d.groupby("track_id").agg(w=("w", "sum"), wu=("wu", "sum"))
        return g["wu"] / g["w"].replace(0, np.nan)

    out["frac_unclassified_all"] = unc_frac(a).reindex(out.index)
    out["frac_unclassified_land"] = unc_frac(l).reindex(out.index)
    out["unclassified_frac_differs"] = ~_close(
        out["frac_unclassified_all"].fillna(-1), out["frac_unclassified_land"].fillna(-1),
        1e-9, 1e-12)
    return out.reset_index()


def reclassification_diagnostics(segs: pd.DataFrame) -> pd.DataFrame:
    """Characterise the confined -> immobile reclassification per analysis.

    `class_final` is `class_dcmss` after "confined segments with D below a
    threshold are relabelled immobile".  This quantifies that step and whether it
    behaves the same way in the All and Land analyses.
    """
    rows = []
    for an in ["All", "Land"]:
        d = segs[(segs["analysis"] == an) & (segs["class_dcmss"] == "confined")].copy()
        if not len(d):
            continue
        d["is_imm"] = d["class_final"] == "immobile"
        g = d.groupby("movie_id").agg(n=("D", "size"), n_imm=("is_imm", "sum"))
        mx = d[d["is_imm"]].groupby("movie_id")["D"].max()
        mn = d[~d["is_imm"]].groupby("movie_id")["D"].min()
        g = g.join(mx.rename("max_D_imm")).join(mn.rename("min_D_conf"))
        both = g[(g["n_imm"] > 0) & (g["n_imm"] < g["n"])]
        clean = (both["max_D_imm"] < both["min_D_conf"])
        rows.append({
            "analysis": an,
            "N_confined_dcmss": len(d),
            "N_reclassified_to_immobile": int(d["is_imm"].sum()),
            "Pct_reclassified": 100 * d["is_imm"].mean(),
            "median_per_movie_reclassified_pct": 100 * (g["n_imm"] / g["n"]).median(),
            "N_movies_with_both_classes": len(both),
            "N_movies_with_clean_D_boundary": int(clean.sum()),
            "global_max_D_reclassified": d.loc[d["is_imm"], "D"].max(),
            "global_min_D_kept_confined": d.loc[~d["is_imm"], "D"].min(),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------- spot export
def export_spots(cfg, retained_ids: set[str], track_first_time: pd.Series,
                 verbose: bool = True) -> pd.DataFrame:
    """Write the cleaned spot observations once, movie by movie.

    All original spot columns (including every fluorescence column) are preserved.
    One column is ADDED: ``time_since_first_detection_s`` for landing-aligned
    analysis; the original ``time_s`` is kept unchanged.
    """
    out_dir = cfg.out_path / "spots"
    out_dir.mkdir(parents=True, exist_ok=True)
    mm = _movie_file_map(cfg.root_path)
    rows, t0 = [], time.time()

    for i, r in enumerate(mm.itertuples(), 1):
        rec = {"movie_id": r.movie_id, "well_id": r.well_id, "status": "ok",
               "n_spots_in": 0, "n_spots_out": 0, "n_tracks_out": 0, "error": ""}
        try:
            sp = pd.read_parquet(r.path)
            rec["n_spots_in"] = len(sp)
            sp = sp[sp["track_id"].isin(retained_ids)]
            if len(sp):
                sp = sp.sort_values(["track_id", "frame"], kind="stable")
                ft = sp["track_id"].map(track_first_time)
                sp = sp.assign(time_since_first_detection_s=sp["time_s"] - ft)
                sp.to_parquet(out_dir / f"{r.movie_id}.parquet", index=False)
                rec["n_spots_out"] = len(sp)
                rec["n_tracks_out"] = sp["track_id"].nunique()
            else:
                rec["status"] = "no_retained_tracks"
        except Exception as e:  # noqa: BLE001
            rec["status"] = "error"
            rec["error"] = f"{type(e).__name__}: {e}"
            if verbose:
                print(f"  !! spot export error {r.movie_id}: {rec['error']}")
        rows.append(rec)
        if verbose and (i % 50 == 0 or i == len(mm)):
            print(f"[spot-export] {i}/{len(mm)} movies ({time.time() - t0:.0f}s)")
    return pd.DataFrame(rows)
