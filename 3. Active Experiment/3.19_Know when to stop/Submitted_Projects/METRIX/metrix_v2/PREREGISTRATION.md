# METRIX-v2 exploratory variant family — pre-registration

Written: 2026-12-18T02:15Z (09:15 ICT), BEFORE any v2 code was written or run.
Author: Claude (Workstream B). Frozen v1 (`src/reliable_sem`, `results/`) and U1 (`claude_u1/`) are read-only.

## Status disclosure (read first)

* The outer (specimen-held-out) labels of all 12 ROIs were EXPOSED earlier in this project
  (`scripts/diagnose_views.py`, the v1 outer run, the U1 run). The author of this document has
  seen the frozen outer per-policy summaries (e.g. that BSE-high changed 0/12 outcomes and that
  low-dwell pair fusion has all-region MAE 11.30 pp). **All v2 outer numbers are therefore
  retrospective/exploratory, not a confirmatory test.** Dropping the BSE-high purchase in V2 is
  motivated by that outer knowledge; this is disclosed, not hidden.
* n = 3 specimens x 4 ROIs; effective sample size for generalisation is ~3 (specimen level).

## Common protocol (all variants)

* Outer folds: `Dataset.folds()` (leave-one-specimen-out), 3 folds.
* Per outer fold, all fitting uses a guarded store (held-out images forbidden) and guarded labels
  (held-out labels raise). Base model / SE offset: `fit_final_v1(outer_train, ...)` exactly as frozen.
* Inner cross-fit (training only): for each of the 2 training specimens h, fit `fit_final_v1` on the
  other training specimen only, compute label-free evidence on h's 4 ROIs -> 8 inner records with
  (bse_low fraction L, calibrated SE fraction S, mask disagreement D = 1 - IoU(low, SE), truth).
* Acquisition: every variant acquires exactly `bse_low` + `se_low` per ROI (no `bse_high`).
  Cost = `view_cost(bse_low) + view_cost(se_low)`, identical to frozen low-dwell pair.
* Estimate: f = w*L + (1-w)*S, w selected on inner records from grid {0.00, 0.05, ..., 1.00}
  minimising inner MAE (mean over the 2 inner specimens of mean |f - truth|); ties -> w closest to 0.5.
* Held-out labels are read only after all decisions of the fold are stored.
* Tolerance 5 pp. Wrong stop = accepted and |error| > 5 pp.
* Mask for IoU of accepted ROIs: `bse_low` Otsu mask (same convention as frozen METRIX_pair).

## Variants (exactly three; all are reported, including failures)

* **V2a** fusion weight w (cross-fitted) + fixed gate T = 0.70 on D (frozen v1 threshold):
  accept iff D <= 0.70, else abstain immediately (no BSE-high).
* **V2b** same w; gate threshold T on D selected on the 8 inner records from grid
  {0.50, 0.55, ..., 0.95, 1.00} maximising inner utility U = (#accepted within 5 pp) - (#accepted
  with error > 5 pp) (abstain = 0); ties -> larger T (higher coverage).
* **V2c** same w; detector-fraction-disagreement gate: accept iff |L - S| <= k, k selected on the
  8 inner records from grid {0.02, 0.04, ..., 0.40, inf} with the same utility U and tie rule
  (larger k). Motivation: U1's u_det component; fraction disagreement is the quantity that actually
  enters the fused estimate, whereas mask IoU was weak in v1 inner validation.

## Metrics (outer, 12 ROIs)

All-region MAE (macro over specimens, all ROIs regardless of acceptance), accepted MAE (macro over
specimens, frozen `benchmark.summarize` convention), coverage, wrong stops (count), IoU of accepted
(macro), n acquisitions, total cost proxy, per-specimen table.

Comparators: frozen rows read verbatim from `results/v1_outer/policies_summary.csv` and
`claude_u1/results/u1_comparison.csv`. Additional v2-computed control: random abstention with the
same per-fold acceptance count as each variant (20 seeds, pair cost), because the relevant null for
an abstention gate is a random gate at matched coverage.

## Success criterion (decided now)

A variant is called "better" only if its all-region MAE is lower than equal-cost random
(11.27 pp) AND, at its coverage, its wrong stops are fewer than the matched-coverage random gate
mean. 0 wrong stops at 0 coverage is NOT success. Given n = 3 specimens and exposed outer labels,
even a "better" result is exploratory only.

## Sanity check

With w = 0.5, the v2 fused estimate must reproduce frozen `METRIX_pair` predictions from
`results/v1_outer/rows.csv` (max abs diff ~0).
