"""Retention statistics and before/after distribution summaries."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CRITERION_ORDER, CRITERION_LABELS

BEFORE_AFTER_VARS = [
    ("n_spots", "number of detected positions"),
    ("duration_s", "observation duration (s)"),
    ("gap_fraction", "global missing-frame fraction"),
    ("max_consec_missing", "maximum consecutive missing frames"),
    ("max_local_gap_density", "maximum local gap density"),
    ("bad_window_fraction", "bad-window fraction"),
    ("frac_unclassified_used", "unclassified fraction"),
    ("n_segments_all", "number of DC-MSS segments (All)"),
]


def overall_summary(cfg, qc: pd.DataFrame, segs: pd.DataFrame,
                    spot_manifest: pd.DataFrame) -> pd.DataFrame:
    n_orig = len(qc)
    n_qc = int(qc["pass_qc"].sum())
    ret = qc["retained"]
    n_ret = int(ret.sum())
    land = qc["in_land_analysis"].astype(bool)
    n_land = int((ret & land).sum())
    n_nonland = int((ret & ~land).sum())
    ids = set(qc.loc[ret, "track_id"])
    n_seg_ret = int(segs[(segs["analysis"] == "All") & segs["track_id"].isin(ids)].shape[0])
    n_seg_land_ret = int(segs[(segs["analysis"] == "Land") & segs["track_id"].isin(ids)].shape[0])
    n_spots_ret = int(spot_manifest["n_spots_out"].sum())

    rows = [
        ("total original trajectories", n_orig, ""),
        ("passing organisers' QC", n_qc, f"{100*n_qc/n_orig:.2f}% of original"),
        ("retained after all cleaning", n_ret,
         f"{100*n_ret/n_orig:.2f}% of original | {100*n_ret/n_qc:.2f}% of QC-passed"),
        ("excluded", n_orig - n_ret,
         f"{100*(n_orig-n_ret)/n_orig:.2f}% of original"),
        ("retained landing trajectories", n_land,
         f"{100*n_land/max(n_ret,1):.2f}% of retained"),
        ("retained non-landing trajectories", n_nonland,
         f"{100*n_nonland/max(n_ret,1):.2f}% of retained"),
        ("retained DC-MSS segments (All)", n_seg_ret, ""),
        ("retained DC-MSS segments (Land)", n_seg_land_ret, ""),
        ("retained detected positions (spots)", n_spots_ret, ""),
        ("movies with exported spots", int((spot_manifest["n_spots_out"] > 0).sum()), ""),
        ("spot files that errored", int((spot_manifest["status"] == "error").sum()), ""),
    ]
    return pd.DataFrame(rows, columns=["metric", "value", "note"])


def _retention_by(qc: pd.DataFrame, keys: list[str], extra: dict | None = None) -> pd.DataFrame:
    g = qc.groupby(keys, dropna=False)
    out = g.agg(N_original=("track_id", "size"),
                N_qc_passed=("pass_qc", "sum"),
                N_retained=("retained", "sum"))
    out["N_excluded"] = out["N_original"] - out["N_retained"]
    out["Retained_pct_original"] = 100 * out["N_retained"] / out["N_original"]
    out["Retained_pct_qc"] = 100 * out["N_retained"] / out["N_qc_passed"].replace(0, np.nan)
    r = qc[qc["retained"]]
    land = r.assign(_l=r["in_land_analysis"].astype(bool)).groupby(keys, dropna=False)["_l"]
    out["N_landing"] = land.sum().reindex(out.index).fillna(0).astype(int)
    out["N_non_landing"] = out["N_retained"] - out["N_landing"]
    out["Landing_pct"] = 100 * out["N_landing"] / out["N_retained"].replace(0, np.nan)
    if extra:
        for name, series in extra.items():
            out[name] = series.reindex(out.index)
    return out.reset_index()


def retention_by_well(qc: pd.DataFrame) -> pd.DataFrame:
    df = _retention_by(qc, ["well_id", "cell_line", "variant", "virus_state", "replicate"])
    cols = ["well_id", "cell_line", "variant", "virus_state", "replicate",
            "N_original", "N_qc_passed", "N_retained", "N_excluded",
            "Retained_pct_original", "Retained_pct_qc",
            "N_landing", "N_non_landing", "Landing_pct"]
    return df[cols].sort_values("well_id").reset_index(drop=True)


def retention_by_condition(qc: pd.DataFrame) -> pd.DataFrame:
    return _retention_by(qc, ["cell_line", "variant", "virus_state"])


def retention_by_movie(qc: pd.DataFrame) -> pd.DataFrame:
    return _retention_by(qc, ["movie_id", "well_id", "cell_line", "variant",
                              "virus_state", "acq_window"])


def retention_extra_tables(qc: pd.DataFrame) -> dict[str, pd.DataFrame]:
    q = qc.copy()
    q["frame_interval_ms_rounded"] = (q["frame_interval_s"] * 1000).round(0)
    return {
        "retention_by_experiment_day": _retention_by(q, ["experiment", "cell_line", "replicate"]),
        "retention_by_acq_window": _retention_by(q, ["acq_window"]),
        "retention_by_frame_interval": _retention_by(q, ["frame_interval_ms_rounded"]),
        "retention_by_motion_state": _retention_by(q, ["dominant_state"]),
        "retention_by_landing_status": _retention_by(q, ["in_land_analysis"]),
    }


def criterion_impact(cfg, qc: pd.DataFrame) -> pd.DataFrame:
    """Independent and sequential impact of each cleaning criterion."""
    n = len(qc)
    rows = []
    running = np.ones(n, dtype=bool)
    for c in cfg.criterion_order:
        v = qc[c].to_numpy(dtype=bool)
        fail_indep = int((~v).sum())
        running = running & v
        rows.append({
            "order": len(rows) + 1,
            "criterion": c,
            "description": CRITERION_LABELS[c],
            "N_failing_independently": fail_indep,
            "Pct_failing_independently": 100 * fail_indep / n,
            "N_remaining_after_sequential": int(running.sum()),
            "Cumulative_retention_pct_of_original": 100 * running.sum() / n,
        })
    n_qc = int(qc["pass_qc"].sum())
    out = pd.DataFrame(rows)
    out["Cumulative_retention_pct_of_qc_passed"] = (
        100 * out["N_remaining_after_sequential"] / n_qc)
    return out


def exclusion_reasons_table(qc: pd.DataFrame) -> pd.DataFrame:
    """Primary exclusion reason counts + co-occurrence of all reasons."""
    prim = (qc.loc[~qc["retained"], "primary_exclusion_criterion"]
            .value_counts().rename_axis("criterion").reset_index(name="N_primary"))
    allf = pd.DataFrame({
        "criterion": CRITERION_ORDER,
        "N_failing_any": [int((~qc[c]).sum()) for c in CRITERION_ORDER],
        "description": [CRITERION_LABELS[c] for c in CRITERION_ORDER],
    })
    out = allf.merge(prim, on="criterion", how="left").fillna({"N_primary": 0})
    out["N_primary"] = out["N_primary"].astype(int)
    n_excl = int((~qc["retained"]).sum())
    out["Pct_of_excluded_primary"] = 100 * out["N_primary"] / max(n_excl, 1)
    nfail = qc.loc[~qc["retained"], "n_failed_criteria"].value_counts().sort_index()
    out.attrs["n_failed_criteria_distribution"] = nfail
    return out


def landing_summary(qc: pd.DataFrame, cmp_df: pd.DataFrame) -> pd.DataFrame:
    land = qc["in_land_analysis"].astype(bool)
    ret = qc["retained"]
    n_land_orig = int(land.sum())
    n_land_qc = int((land & qc["pass_qc"]).sum())
    n_land_ret = int((land & ret).sum())
    rows = [
        ("original landing trajectories", n_land_orig,
         f"{100*n_land_orig/len(qc):.2f}% of all original"),
        ("QC-passed landing trajectories", n_land_qc, ""),
        ("retained landing trajectories (Dataset B / C)", n_land_ret,
         f"{100*n_land_ret/max(n_land_orig,1):.2f}% of original landing | "
         f"{100*n_land_ret/max(n_land_qc,1):.2f}% of QC-passed landing"),
        ("original non-landing trajectories", int((~land).sum()),
         f"{100*(~land).sum()/len(qc):.2f}% of all original"),
        ("retained non-landing trajectories", int((~land & ret).sum()), ""),
    ]
    if len(cmp_df):
        c = cmp_df
        both = int((c["has_all"] & c["has_land"]).sum())
        ident = int(c["identical"].sum())
        rows += [
            ("landing tracks with both All and Land segmentation", both,
             f"{100*both/len(c):.2f}% of landing"),
            ("landing tracks missing a Land segmentation", int((~c["has_land"]).sum()), ""),
            ("landing tracks with IDENTICAL All vs Land segmentation", ident,
             f"{100*ident/max(both,1):.2f}% of those with both"),
            ("landing tracks with DIFFERING All vs Land segmentation", both - ident,
             f"{100*(both-ident)/max(both,1):.2f}% of those with both"),
            ("landing tracks where the unclassified fraction differs",
             int(c["unclassified_frac_differs"].sum()), ""),
        ]
    return pd.DataFrame(rows, columns=["metric", "value", "note"])


def before_after_stats(qc: pd.DataFrame) -> pd.DataFrame:
    """Descriptive statistics of key variables before vs after cleaning."""
    base = qc[qc["pass_qc"]]
    after = qc[qc["retained"]]
    rows = []
    for col, label in BEFORE_AFTER_VARS:
        if col not in qc.columns:
            continue
        for name, d in (("before (QC-passed)", base), ("after (retained)", after)):
            s = pd.to_numeric(d[col], errors="coerce").dropna()
            rows.append({
                "variable": col, "label": label, "population": name, "n": len(s),
                "mean": s.mean(), "std": s.std(), "min": s.min(),
                "p25": s.quantile(.25), "median": s.median(), "p75": s.quantile(.75),
                "p90": s.quantile(.90), "p99": s.quantile(.99), "max": s.max(),
            })
    land_rows = []
    for name, d in (("before (QC-passed)", base), ("after (retained)", after)):
        l = d["in_land_analysis"].astype(bool)
        land_rows.append({"variable": "in_land_analysis", "label": "landing status",
                          "population": name, "n": len(d), "mean": l.mean(),
                          "std": np.nan, "min": 0, "p25": np.nan, "median": np.nan,
                          "p75": np.nan, "p90": np.nan, "p99": np.nan, "max": 1})
    return pd.DataFrame(rows + land_rows)
