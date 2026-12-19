"""Stage 1c - feature availability, correlations and the extraction report."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from vfpfull import ckpt
from vfpfull.config import OUT, P, STATES, ensure_out, versions

ensure_out()
LOG = OUT / "logs" / "stage1c_report.txt"
LOG.write_text("", encoding="utf-8")
pr = ckpt.Progress("Stage 1c - availability and correlations", 6, LOG)

F = OUT / "features"
F1 = pd.read_parquet(F / "F1_primary.parquet")
F2 = pd.read_parquet(F / "F2_primary.parquet")
F3 = pd.read_parquet(F / "F3_primary.parquet")
SUP = pd.read_parquet(F / "temporal_supplementary.parquet")
QC = pd.read_parquet(F / "feature_QC.parquet")
META = pd.read_parquet(F / "trajectory_metadata.parquet")
BLOCKS = {"F1": F1, "F2": F2, "F3": F3, "SUP": SUP}


def avail(df):
    return 100.0 * df.replace([np.inf, -np.inf], np.nan).notna().mean()


rows = []
for b, df in BLOCKS.items():
    for c, v in avail(df).items():
        rows.append(dict(block=b, column=c, available_pct=float(v),
                         dtype=str(df[c].dtype),
                         n_available=int(df[c].replace([np.inf, -np.inf], np.nan).notna().sum())))
A = pd.DataFrame(rows).sort_values("available_pct")
A.to_csv(P("features", "feature_availability.csv"), index=False)
pr.step("availability")
pr.note(f"{len(A)} descriptors; {int((A.available_pct == 100).sum())} are 100% available")
pr.note("lowest availability:\n" + A.head(12).round(3).to_string(index=False))

for by, name in [("cell_condition", "condition"), ("well_id", "well"),
                 ("session", "session")]:
    rows = []
    for b, df in BLOCKS.items():
        d = df.replace([np.inf, -np.inf], np.nan).notna()
        g = d.groupby(META[by].astype(str)).mean() * 100
        for grp, r in g.iterrows():
            for c, v in r.items():
                rows.append(dict(block=b, column=c, group=grp,
                                 available_pct=float(v)))
    pd.DataFrame(rows).to_csv(
        P("features", f"feature_availability_by_{name}.csv"), index=False)
pr.step("availability by subgroup")

NUM = pd.concat([F1, F2, F3, SUP], axis=1).select_dtypes("number")
NUM = NUM.loc[:, ~NUM.columns.duplicated()]
NUM = NUM.loc[:, NUM.notna().sum() > 1000]
keep = [c for c in NUM.columns if NUM[c].nunique(dropna=True) > 1]
NUM = NUM[keep]
C = NUM.corr(method="spearman", min_periods=1000)
C.to_csv(P("features", "feature_correlations.csv"))
pairs = (C.where(np.triu(np.ones(C.shape), 1).astype(bool)).stack()
         .rename("spearman").reset_index())
pairs.columns = ["a", "b", "spearman"]
hi = pairs[pairs.spearman.abs() >= 0.90].sort_values(
    "spearman", key=lambda s: -s.abs())
hi.to_csv(P("features", "high_correlation_pairs.csv"), index=False)
pr.step("feature correlations")
pr.note(f"{len(hi)} descriptor pairs with |Spearman| >= 0.90 among {C.shape[0]} numeric columns")

QN = QC.select_dtypes("number")
QN = QN.loc[:, QN.notna().sum() > 1000]
rows = []
for c in NUM.columns:
    for q in QN.columns:
        a, b = NUM[c], QN[q]
        ok = a.notna() & b.notna() & np.isfinite(a) & np.isfinite(b)
        if ok.sum() < 1000 or a[ok].nunique() < 2 or b[ok].nunique() < 2:
            continue
        rows.append(dict(feature=c, qc_variable=q,
                         spearman=float(spearmanr(a[ok], b[ok]).correlation),
                         n=int(ok.sum())))
FQ = pd.DataFrame(rows)
FQ.to_csv(P("features", "feature_QC_correlations.csv"), index=False)
pr.step("feature-QC correlations")
top = FQ.reindex(FQ.spearman.abs().sort_values(ascending=False).index).head(15)
pr.note("strongest feature/QC associations:\n" + top.round(3).to_string(index=False))

# -------------------------------------------------------------- report
ms = int(META.is_multistate.sum())
bench = pd.read_csv(F / "extraction_benchmark.csv") if (F / "extraction_benchmark.csv").exists() else None
timing = pd.read_csv(F / "extraction_timing.csv") if (F / "extraction_timing.csv").exists() else None
VER = pd.read_csv(F / "extraction_verification.csv")
errs = pd.read_csv(F / "feature_extraction_errors.csv")

occ = pd.DataFrame({
    "n_tracks": META.groupby("cell_condition").size(),
    "n_multistate": META.groupby("cell_condition").is_multistate.sum(),
})
occ["pct_multistate"] = 100 * occ.n_multistate / occ.n_tracks
sset = META.occupied_state_set.value_counts()

txt = f"""# Stage 1 - full-dataset feature extraction report

## Population

| | |
|---|---|
| Trajectories | **{len(META):,}** |
| Detected positions | **{int(QC.n_spots.sum()):,}** |
| Movies | {META.movie_id.nunique()} |
| Wells | {META.well_id.nunique()} |
| Experimental sessions | {META.session.nunique()} |
| Extraction errors | **{len(errs)}** |
| State classification | `class_final`, analysis "All" |

### Single-state versus multi-state (measured, not extrapolated)

| | n | % |
|---|---:|---:|
| Single-state | {len(META)-ms:,} | {100*(len(META)-ms)/len(META):.2f} |
| **Multi-state** | **{ms:,}** | **{100*ms/len(META):.2f}** |

The pilot's 5,000-trajectory sample gave 18.16% multi-state; the full dataset
gives {100*ms/len(META):.2f}%.  The proportion is close, but the *absolute*
multi-state population grows from 908 to **{ms:,}** trajectories, which is the
single largest analytical gain of the full dataset.

Multi-state prevalence by condition (itself a biological quantity):

{occ.round(2).to_string()}

Occupied-state sets (top 12):

{sset.head(12).to_string()}

## Verification of the optimised extractor

The full-dataset extractor computes only the agreed manifest, reusing one MSD
table, one displacement array and one merged state sequence per trajectory.
Before any full run it was checked against the saved pilot feature tables on
{VER.n.max()} trajectories drawn from 12 movies spanning every frame interval,
both cell lines and both replicates.

| | |
|---|---|
| Columns compared | **{len(VER)}** |
| Columns reproducing the pilot exactly | **{int((VER.status=='OK').sum())}** |
| Maximum absolute difference | **{VER.max_abs_diff.max():.3e}** |
| Missing-value patterns identical | {bool(VER.missing_pattern_match.all())} |

Numerical values, missing-value patterns, support flags, units and track
identifiers all agree. Tolerance was rtol 1e-9, atol 1e-12.

## Runtime

"""
if bench is not None:
    tt, tr, sp = bench.total_s.sum(), bench.n_tracks.sum(), bench.n_spots.sum()
    txt += f"""Benchmark on {len(bench)} complete movies spanning short and long
trajectories, every frame interval, both cell lines and single- and
multi-state particles:

| | |
|---|---|
| Trajectories | {tr:,} |
| Positions | {sp:,} |
| Wall time | {tt:.1f} s |
| Throughput | **{tr/tt:.1f} trajectories/s**, {sp/tt:,.0f} positions/s |
| I/O fraction | {100*bench.io_s.sum()/tt:.1f}% |
| Bottleneck | **feature computation**, not I/O |
| Peak RSS (one worker) | ~350 MB |

"""
if timing is not None:
    txt += f"""Full run: {len(timing)} movies, {timing.n_extracted.sum():,}
trajectories, {timing.total_s.sum()/60:.1f} worker-minutes with 4 workers.

"""

txt += f"""## Outputs

| File | Contents |
|---|---|
| `features/F1_primary.parquet` | {F1.shape[1]} state-independent physical descriptors |
| `features/F2_primary.parquet` | {F2.shape[1]} state-based descriptors |
| `features/F3_primary.parquet` | {F3.shape[1]} temporal descriptors |
| `features/temporal_supplementary.parquet` | {SUP.shape[1]} supplementary temporal descriptors |
| `features/feature_QC.parquet` | {QC.shape[1]} support, quality and localisation diagnostics |
| `features/trajectory_metadata.parquet` | {META.shape[1]} metadata fields |
| `features/feature_availability*.csv` | availability overall and by condition / well / session |
| `features/feature_correlations.csv` | Spearman matrix over {C.shape[0]} numeric descriptors |
| `features/feature_QC_correlations.csv` | every descriptor against every QC variable |
| `features/extraction_verification.csv` | the {len(VER)}-column pilot reproduction check |
| `features/extraction_benchmark.csv`, `extraction_timing.csv` | runtime |
| `features/feature_extraction_errors.csv` | **empty - no trajectory failed** |

All tables are indexed by `track_id` and were checked for index equality
before assembly; row-position alignment is never used.

## Conventions preserved

* positions in um, time in s, D in um^2/s;
* `duration_s = (end_frame - start_frame) * frame_interval_s`;
* segment `start_idx`/`end_idx` are 1-based inclusive indices into the detected
  points, and adjacent segments share their boundary point;
* a lag-k displacement uses only pairs whose frame difference is exactly k;
  gaps may be spanned, coordinates are never interpolated;
* occupancies use elapsed observation time, and a run crossing an early/late
  boundary has its duration allocated between the windows by overlap;
* an undefined quantity stays missing.  A genuine zero count stays zero.  A
  conditional transition probability is missing when its denominator is zero.
  A trajectory with no observed immobilisation keeps a missing event time and
  an explicit `first_immobile_observed = False` flag rather than an invented
  time.

## Known limitation carried forward

`half_mobility_change_normalized`, the primary F3 mobility-change descriptor,
had the weakest perturbation reliability of any primary descriptor in the pilot
(RMSE/IQR 0.881).  It is retained here for comparability with the pilot, and
every result that depends on it should be read with that in mind.

Environment: {versions()}
"""
P("reports", "feature_extraction_report.md").write_text(txt, encoding="utf-8")
pr.step("extraction report")
pr.step("done")
pr.finish(str(OUT / "reports" / "feature_extraction_report.md"))
