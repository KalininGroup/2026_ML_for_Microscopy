"""Branch A, step 0 - define and verify the homogeneous S24 Calu-3 population.

Verifies the inventory figures of request A1 against the data, then materialises
the S24 training population by SUBSETTING the already-extracted descriptor
tables into a new output directory. Trajectory-level feature extraction is not
repeated and no descriptor definition is touched.

Nothing under any existing output directory is modified. S20 and S33 stay
entirely outside this population and are not written anywhere here.

Usage
    set VFP_OUT=feature_clustering_S24_primary_v1
    python run/s0_population.py
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

os.environ.setdefault("VFP_OUT", "feature_clustering_S24_primary_v1")

from vfpfull.config import CLEANED, OUT, P, ensure_out, write_versions
from vfpfull.ckpt import Progress
from vfpfull.prep import Preprocessor

SOURCE = CLEANED / "feature_clustering_full_primary_v1"
SETTING = "S24"
CELL_LINE = "Calu-3"
COMBOS = ["F1", "F2", "F3", "F1+F2", "F1+F3", "F2+F3", "F1+F2+F3"]

#: the figures stated in request A1, to be verified rather than assumed
EXPECTED = {"n_trajectories": 29916, "n_movies": 129, "n_wells": 13,
            "n_conditions": 4, "n_multistate": 5347,
            "min_frac_eligible": 0.9865}

ensure_out()
LOG = OUT / "logs" / "s0_population.txt"
LOG.write_text("", encoding="utf-8")
pr = Progress("Branch A step 0/8 - S24 population", 5, LOG)
pr.note(f"source descriptors : {SOURCE / 'features'}")
pr.note(f"destination        : {OUT}")

# ------------------------------------------------------------------ sources
SF = SOURCE / "features"
META = pd.read_parquet(SF / "trajectory_metadata.parquet")
ACQ = pd.read_csv(CLEANED / "day_effect_investigation_wuhan_v1" / "tables"
                  / "t8_movie_acquisition_all.csv")
SETTING_OF_RATE = {19.9: "S20", 20.0: "S20", 23.8: "S24", 23.9: "S24",
                   33.1: "S33", 49.8: "S50"}
ACQ["setting"] = ACQ.frame_interval_nominal_ms.map(SETTING_OF_RATE).fillna("unknown")
META = META.join(ACQ.set_index("movie_id")[["setting"]], on="movie_id")
META["setting"] = META.setting.fillna("unknown")

sel = (META.setting == SETTING) & (META.cell_line == CELL_LINE)
IDX = META.index[sel]
S = META.loc[IDX]
pr.note(f"\nacquisition setting key: nominal frame interval (exact metadata). "
        f"The field-of-view extent associated with {SETTING} (~141.7 um) is "
        f"INFERRED from the spread of detections and is not independently "
        f"verified against camera records.")

# ------------------------------------------------------------- verification
obs = {"n_trajectories": int(len(S)), "n_movies": int(S.movie_id.nunique()),
       "n_wells": int(S.well_id.nunique()),
       "n_conditions": int(S.cell_condition.nunique()),
       "n_multistate": int(S.is_multistate.astype(bool).sum())}
ver = [{"quantity": k, "expected": v, "observed": obs[k], "match": obs[k] == v}
       for k, v in EXPECTED.items() if k in obs]

X = pd.concat([pd.read_parquet(SF / "F1_primary.parquet"),
               pd.read_parquet(SF / "F2_primary.parquet"),
               pd.read_parquet(SF / "F3_primary.parquet")], axis=1)
SUP = pd.read_parquet(SF / "temporal_supplementary.parquet")
QC = pd.read_parquet(SF / "feature_QC.parquet")
XS = X.loc[IDX]

elig = []
for combo in COMBOS:
    pp = Preprocessor(combo)
    idx = pp.eligible_index(XS)
    elig.append({"representation": combo, "n_eligible": int(len(idx)),
                 "frac_eligible": len(idx) / len(XS),
                 "n_incomplete": int(len(XS) - len(idx)),
                 "dropped_by_redundancy": ";".join(pp.removed) or "none",
                 "n_multistate_eligible": int(S.loc[idx].is_multistate.astype(bool).sum())})
EL = pd.DataFrame(elig)
ver.append({"quantity": "min_frac_eligible",
            "expected": EXPECTED["min_frac_eligible"],
            "observed": round(float(EL.frac_eligible.min()), 6),
            "match": bool(EL.frac_eligible.min() >= EXPECTED["min_frac_eligible"] - 5e-5)})
V = pd.DataFrame(ver)
V.to_csv(P("features", "s24_population_verification.csv"), index=False)
pr.note("\nverification of the A1 inventory figures:\n" + V.to_string(index=False))
if not V.match.all():
    pr.note("!! MISMATCH against the stated inventory - reported, not corrected")
pr.step("verification")

# ------------------------------------------------------------- composition
comp = S.groupby(["cell_condition", "replicate", "well_id", "acq_window"]).agg(
    n_movies=("movie_id", "nunique"), n_trajectories=("movie_id", "size"),
    n_multistate=("is_multistate", "sum"),
    inoculum_uL=("inoculum_uL", "first")).reset_index()
comp.to_csv(P("features", "s24_population_composition.csv"), index=False)
pr.note("\ncomposition by condition and day (movies / trajectories):\n"
        + S.pivot_table(index="cell_condition", columns="replicate",
                        values="movie_id",
                        aggfunc=lambda v: f"{v.nunique()} / {len(v)}",
                        fill_value="-").to_string())
pr.note("\nNOTE: Omicron is present on D1 only - Omicron D1-vs-D2 repeatability "
        "is structurally unavailable in S24 and must be reported as missing, "
        "never as zero. NL63-active D2 is a single well with 3 movies.")
pr.note("\neligibility per representation:\n" + EL.round(6).to_string(index=False))
EL.to_csv(P("features", "s24_representation_eligibility.csv"), index=False)
pr.step("composition")

# -------------------------------------------------------- materialise files
DEST = OUT / "features"
DEST.mkdir(parents=True, exist_ok=True)
written = []
for name in ("F1_primary", "F2_primary", "F3_primary",
             "temporal_supplementary", "feature_QC", "trajectory_metadata"):
    src = META if name == "trajectory_metadata" else pd.read_parquet(SF / f"{name}.parquet")
    sub = src.loc[IDX]
    assert sub.index.equals(IDX), f"{name}: index alignment failure"
    sub.to_parquet(DEST / f"{name}.parquet")
    written.append({"file": f"{name}.parquet", "rows": len(sub),
                    "columns": sub.shape[1]})
pd.DataFrame(written).to_csv(P("features", "s24_materialised_files.csv"), index=False)
pr.note("\nsubset descriptor tables written (extraction NOT repeated):\n"
        + pd.DataFrame(written).to_string(index=False))
pr.step("descriptor subsets")

# -------------------------------------------------------------- manifests
pd.Series(IDX, name="track_id").to_frame().to_parquet(
    P("features", "eligible_track_ids.parquet"))
manifest = {
    "population": "S24_Calu3",
    "definition": "retained Calu-3 trajectories whose movie has nominal frame "
                  "interval ~23.9 ms (setting S24)",
    "setting_key": "nominal frame interval from the export (exact metadata)",
    "inferred_field_extent_um": 141.696,
    "inferred_extent_caveat": "inferred from the spread of detections; not "
                              "independently verified against camera metadata",
    "source_features": str(SF),
    "n_trajectories": obs["n_trajectories"], "n_movies": obs["n_movies"],
    "n_wells": obs["n_wells"], "n_sessions": int(S.experiment.nunique()),
    "n_conditions": obs["n_conditions"], "n_multistate": obs["n_multistate"],
    "frac_of_cleaned_dataset": round(len(S) / len(META), 6),
    "excluded_settings": ["S20", "S33", "S50"],
    "excluded_settings_note": "reserved for future transfer, generalisation and "
                              "acquisition-robustness work; they take no part in "
                              "preprocessing, scaling, PCA or clustering fitting",
    "descriptor_definitions": "unchanged from the full-dataset primary analysis",
    "feature_extraction_repeated": False,
    "structurally_unavailable_comparisons": [
        "Omicron BA.1 D1 vs D2 (no Omicron movie at S24 on D2)",
        "any cell-line contrast (S24 contains only Calu-3)"],
    "limited_support_comparisons": [
        "NL63 active D1 vs D2 (D2 side is 3 movies in 1 well, 262 trajectories)"],
}
(P("features", "s24_population_manifest.json")).write_text(
    json.dumps(manifest, indent=2), encoding="utf-8")
write_versions()
pr.note("\nmanifest:\n" + json.dumps(manifest, indent=2))
pr.step("manifests")

# ------------------------------------------------- multi-state sub-population
MS = S.index[S.is_multistate == 1]
pr.note(f"\nmulti-state sub-population before representation-specific "
        f"exclusions: {len(MS):,} trajectories "
        f"({100 * len(MS) / len(S):.2f}% of S24), "
        f"{S.loc[MS].movie_id.nunique()} movies, "
        f"{S.loc[MS].well_id.nunique()} wells")
pr.note(S.loc[MS].groupby("cell_condition").size().to_string())
pr.step("multi-state sub-population")
pr.finish(str(OUT))
