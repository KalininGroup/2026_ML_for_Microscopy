"""Generation of the final markdown cleaning report."""
from __future__ import annotations

import datetime as _dt
from pathlib import Path

import pandas as pd

LIMITATIONS = [
    "The selected thresholds are provisional exploratory thresholds, not experimentally "
    "validated measurement-reliability limits. They are centralised in "
    "`config/cleaning_config.json` and are intended to be varied in the planned "
    "sensitivity analysis.",
    "The handling of missing detections in the original MATLAB DC-MSS implementation is "
    "unknown: we do not know whether actual elapsed times were used, whether successive "
    "detected positions were treated as equally spaced, whether missing coordinates were "
    "interpolated, or whether a gap-aware MSD was used.",
    "The existing diffusion coefficients exhibit a positive association with the "
    "missing-frame fraction. This may reflect computational bias, tracking errors, "
    "localisation uncertainty or genuine physical differences. The original D values "
    "must not be assumed unbiased or treated as physical ground truth.",
    "Short trajectories may provide insufficient information for certain future physical "
    "descriptors; the retained population still contains trajectories close to the "
    "20-point minimum.",
    "Trajectory duration and the number of DC-MSS segments are strongly associated, so "
    "segment-count-based descriptors are confounded by observation duration.",
    "Strict minimum-length filtering disproportionately excludes NL63 trajectories, which "
    "is why permissive length thresholds were chosen.",
    "Restrictive gap filtering can change the representation of different motion states "
    "(immobile- and confined-dominant trajectories are affected most).",
    "Different acquisition frame intervals (≈0.020, 0.024, 0.033, 0.050 s) can affect "
    "physical motion descriptors and the DC-MSS classification itself.",
    "Motion states during missing observations are not experimentally known; segments are "
    "allowed to span missing frames and no state is assigned to those frames.",
    "Trajectory duration is an observation duration, not necessarily the true virus-cell "
    "interaction duration (photobleaching, defocusing and tracking breaks truncate it).",
    "Landing events represent first detection during recording and do not necessarily "
    "correspond to confirmed molecular attachment.",
    "Cell line and experimental day are confounded: LLC was imaged in one experiment, "
    "Calu-3 in two others.",
    "Individual trajectories from the same movie or well are not statistically "
    "independent; well-level or movie-level aggregation is required for inference.",
    "Trajectories shorter than the local-gap window (expected_frames < W) are retained "
    "without local-gap evaluation if they pass all other criteria; they are explicitly "
    "flagged with `local_gap_status == 'too_short'`.",
]


def _md_table(df: pd.DataFrame, floatfmt: str = "{:.2f}", max_rows: int | None = None) -> str:
    d = df if max_rows is None else df.head(max_rows)
    def fmt(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else floatfmt.format(v)
        if isinstance(v, (int,)) or hasattr(v, "dtype") and str(getattr(v, "dtype", "")).startswith("int"):
            return f"{int(v):,}"
        return "" if v is None or (isinstance(v, float) and pd.isna(v)) else str(v)
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    body = ["| " + " | ".join(fmt(v) for v in row) + " |" for row in d.itertuples(index=False)]
    return "\n".join([head, sep] + body)


def write_report(cfg, res: dict, path: Path) -> None:
    cf = cfg
    o = res
    now = _dt.datetime.now().strftime("%Y-%m-%d %H:%M")
    L = []
    A = L.append

    A("# Trajectory cleaning, quality control and dataset preparation")
    A("")
    A(f"*Generated {now} — single-virus tracking ML hackathon (SARS-CoV-2 surface dynamics).*")
    A("")
    A("This report documents **data cleaning, QC and dataset preparation only**. "
      "No fingerprint extraction, dimensionality reduction or clustering was performed.")
    A("")

    # ---------------------------------------------------------------- 1. config
    A("## 1. Configuration")
    A("")
    A("All thresholds are centralised in `config/cleaning_config.json` and can be changed "
      "to re-run the pipeline unmodified.")
    A("")
    A("```python")
    A(f"MIN_SPOTS                = {cf.MIN_SPOTS}")
    A(f"MIN_DURATION_S           = {cf.MIN_DURATION_S}")
    A(f"MAX_GAP_FRAC             = {cf.MAX_GAP_FRAC}")
    A(f"MAX_UNCLASSIFIED_FRAC    = {cf.MAX_UNCLASSIFIED_FRAC}")
    A("")
    A(f"LOCAL_WINDOW_S           = {cf.LOCAL_WINDOW_S}")
    A(f"BAD_WINDOW_GAP_THRESHOLD = {cf.BAD_WINDOW_GAP_THRESHOLD}")
    A(f"MAX_BAD_WINDOW_FRAC      = {cf.MAX_BAD_WINDOW_FRAC}")
    A("```")
    A("")
    A(f"The local window size is computed **per movie** as "
      f"`W = max(1, round({cf.LOCAL_WINDOW_S} / frame_interval_s))`. "
      f"Observed values: {o['W_summary']}.")
    A("")

    # ------------------------------------------------------------ 2. validation
    A("## 2. Technical data validation")
    A("")
    A("Validation was performed at all three data levels **before** applying the cleaning "
      "thresholds. Every check is stored as its own Boolean column in "
      "`qc/trajectory_qc.parquet`; ambiguous inconsistencies are flagged, never silently "
      "corrected.")
    A("")
    A("### 2.1 Checks that cause exclusion (`pass_technical_validation`)")
    A("")
    A(_md_table(o["tech_table"]))
    A("")
    A("### 2.2 Advisory checks (reported, never cause exclusion)")
    A("")
    A(_md_table(o["adv_table"]))
    A("")
    A("### 2.3 Detected inconsistencies")
    A("")
    for line in o["inconsistencies"]:
        A(f"- {line}")
    A("")

    # ----------------------------------------------------------- 3. gap analysis
    A("## 3. Missing-frame analysis")
    A("")
    A("Missing detections are absent from the spot tables (they are **not** NaN rows). For "
      "every trajectory the gap quantities were recomputed independently from the actual "
      "frame sequence and compared with the organisers' `n_gaps` column:")
    A("")
    A("```python")
    A("expected_frames = end_frame - start_frame + 1")
    A("missing_frames  = expected_frames - n_spots")
    A("gap_fraction    = missing_frames / expected_frames")
    A("```")
    A("")
    for line in o["gap_notes"]:
        A(f"- {line}")
    A("")
    A("### 3.1 Local gap density")
    A("")
    A("For each trajectory the complete expected frame sequence between first and last "
      "detection is built as `0 = detected`, `1 = missing`. A window of `W` frames is slid "
      "**one frame at a time**; only complete windows are evaluated. A window is *bad* when "
      f"`local_gap_fraction > {cf.BAD_WINDOW_GAP_THRESHOLD}`.")
    A("")
    A(_md_table(o["local_gap_table"]))
    A("")
    A("Trajectories with `expected_frames < W` cannot be evaluated. These are marked "
      "`local_gap_status == 'too_short'`, receive NaN local-gap metrics, and are **allowed "
      "to pass** the local-gap criterion (to avoid introducing a second duration threshold). "
      "Trajectories whose local-gap computation failed because of missing or invalid spot "
      "data (`no_spot_data` / `invalid_spot_data`) are **not** auto-accepted.")
    A("")

    # ------------------------------------------------------------- 4. retention
    A("## 4. Overall retention")
    A("")
    A(_md_table(o["overall"]))
    A("")
    A("### 4.1 Comparison with the provisional reference counts")
    A("")
    A(_md_table(o["ref_table"]))
    A("")
    A(f"- {o['ref_notes'][0]}")
    A("")
    A(_md_table(o["ref_strict_table"]))
    A("")
    for line in o["ref_notes"][1:]:
        A(f"- {line}")
    A("")

    A("### 4.2 Impact of individual cleaning criteria")
    A("")
    A("Sequential filtering order (also used for the primary exclusion reason): "
      + " → ".join(f"`{c}`" for c in cf.criterion_order) + ".")
    A("")
    A(_md_table(o["impact"]))
    A("")
    A("A trajectory can fail several criteria at once; `qc/trajectory_qc.parquet` stores "
      "**all** applicable reasons in `exclusion_reasons`, the count in `n_failed_criteria` "
      "and the first failure in the documented order in `primary_exclusion_reason`.")
    A("")
    A(_md_table(o["excl"]))
    A("")

    A("### 4.3 Retention by well")
    A("")
    A("See `qc/retention_by_well.csv` and `reports/figures/retention_by_well_qc.png`.")
    A("")
    A(_md_table(o["well"]))
    A("")
    for line in o["well_notes"]:
        A(f"- {line}")
    A("")

    A("### 4.4 Retention by experimental condition")
    A("")
    A(_md_table(o["cond"]))
    A("")
    A("### 4.5 Retention by other strata")
    A("")
    for name, tbl in o["extra_tables"].items():
        A(f"**{name.replace('_', ' ')}**")
        A("")
        A(_md_table(tbl, max_rows=30))
        A("")
    A("Per-movie retention is in `qc/retention_by_movie.csv` (275 rows).")
    A("")

    A("### 4.6 Distributions before vs after cleaning")
    A("")
    A("See `reports/figures/before_after_distributions.png`.")
    A("")
    A(_md_table(o["ba"], max_rows=40))
    A("")

    # --------------------------------------------------------------- 5. segments
    A("## 5. Segment-level quality control")
    A("")
    A("The original DC-MSS segmentation is **preserved unchanged**. No segmentation, "
      "diffusion coefficient or classification was recomputed; no coordinate was "
      "interpolated; no trajectory was split, merged or truncated. Both `class_dcmss` and "
      "`class_final` are kept, with `class_final` as the default state representation, and "
      "consecutive same-state segments are left unmerged.")
    A("")
    A("Per-segment gap metrics were computed for **both** the `All` and `Land` "
      "segmentations and stored in `qc/segment_qc.parquet`. **No segment is excluded on a "
      "gap threshold** — the metrics are retained for feature-specific QC later.")
    A("")
    A(_md_table(o["seg_table"]))
    A("")

    # ----------------------------------------------------------------- 6. landing
    A("## 6. Landing trajectories and the All vs Land segmentation")
    A("")
    A(_md_table(o["landing"]))
    A("")
    A("### 6.1 All vs Land comparison")
    A("")
    A("For every landing trajectory the `All` and `Land` segmentations were compared on "
      "segment count, boundaries (`start_idx`, `end_idx`, `start_frame`, `end_frame`, "
      "`n_points`), both classifications, `D`, `conf_radius`, `mss_slope`, `duration_s`, "
      "segment centres and all generalised moments, with relative tolerance "
      f"{cf.all_vs_land_rtol:g} / absolute tolerance {cf.all_vs_land_atol:g}.")
    A("")
    A(_md_table(o["land_cmp"]))
    A("")
    for line in o["land_notes"]:
        A(f"- {line}")
    A("")
    A("**Reclassification diagnostics (confined -> immobile, by analysis):**")
    A("")
    A(_md_table(o["reclass"], floatfmt="{:.6g}"))
    A("")
    A("The **`All` segmentation is the common reference** for all primary cleaned datasets, "
      "so that the general and landing populations stay comparable. The original `Land` "
      "segmentation is preserved separately in "
      "`datasets/landing/segments_land.parquet` for landing-specific and sensitivity "
      "analyses. Landing membership was **not** changed by any difference between the two "
      "segmentations.")
    A("")

    # ----------------------------------------------------------------- 7. outputs
    A("## 7. Final datasets")
    A("")
    A(_md_table(o["datasets"]))
    A("")
    A("```text")
    A(o["tree"])
    A("```")
    A("")
    A("### 7.1 Internal consistency verification")
    A("")
    for line in o["verify"]:
        A(f"- {line}")
    A("")

    # ------------------------------------------------------------ 8. limitations
    A("## 8. Methodological limitations")
    A("")
    for i, lim in enumerate(LIMITATIONS, 1):
        A(f"{i}. {lim}")
    A("")

    A("## 9. Next steps (not performed here)")
    A("")
    A("Fingerprint extraction, feature scaling, PCA/UMAP, clustering and biological "
      "interpretation are deliberately **out of scope** of this stage. The sensitivity "
      "grid reserved for the next stage is stored in `vtclean/config.py` "
      "(`SENSITIVITY_GRID`).")
    A("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(L), encoding="utf-8")
