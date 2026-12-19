# Acquisition replay — Challenge 3.19

All strategies are replayed on the same 12 registered regions from
3 specimens, evaluated leave-one-specimen-out (LOSO) where fitting is
involved. Tolerance for a wrong stop is 5 percentage points (pp).
Cost is the documented dwell-based proxy (dwell µs × megapixels,
µs·Mpx), not instrument time or dose. Sources:
`results/results_real_v2.csv` (classical/baseline strategies),
`results/results_final_mixed_synthetic_gpu_v1_ensemble.csv` and
`results/summary_final_mixed_synthetic_gpu_v1.json` (final model),
`results/FINAL_DECISION_TRACE.csv` (per-region decisions).

## Strategy comparison (error, coverage, wrong-stop, cumulative cost)

| Strategy | Views bought | Accepted MAE (pp) | Coverage | Wrong-stop rate | Mean cumulative cost (µs·Mpx) |
|---|---|---:|---:|---:|---:|
| Training-average fraction (sanity baseline) | none | 14.26 | 12/12 | 1.00 | 0.00 |
| Always low (starter binary Otsu, BSE-low) | BSE-low | 15.67 | 12/12 | 0.75 | 0.42 |
| Always high | high-dwell pair | 14.48 | 12/12 | 0.58 | 10.91 |
| Always all 4 views | SE/BSE × low/high | 13.03 | 12/12 | 0.67 | 21.81 |
| Random upgrades (cost-matched, 20 seeds) | random | 15.05 | 12/12 | 0.66 | 5.66 |
| Classical SE 3-class Otsu, accept all | BSE-low → request SE-low | 7.54 | 12/12 | 0.50 | 0.84 |
| Conservative classical policy (LOSO-calibrated) | BSE-low → request SE-low, then accept/flag | 3.19 | 1/12 | 0.00 | 0.84 |
| Final mixed-synthetic hybrid, accept all | SE-low + BSE-low | 4.58 | 12/12 | 0.42 | 0.84 |
| Final hybrid + seed-std stopping rule (LOSO-calibrated) | SE-low + BSE-low, then accept/flag | 4.83 | 10/12 | 0.40 | 0.84 |

Reading: buying more/expensive views with a weak estimator does not
help — always-all-4 costs 21.81 (≈26× the cheap pair) and still
errors 13.03 pp, worse than the cheap classical estimator. Random
upgrades (15.05 pp at cost 5.66) are likewise dominated. The gain
comes from fixing the estimator on the two cheap views, then using
uncertainty to decide accept vs flag. Calibrated stopping is the
open problem: the conservative classical rule is safe (0 wrong
stops) but accepts only 1/12; the final model's seed-std rule
accepts 10/12 but 40% of stops are wrong.

## Decision trace: when extra observations help and when they do not

`results/FINAL_DECISION_TRACE.csv` gives, for every region: the
initial BSE-low estimate, the request for SE-low, the classical and
final estimates, uncertainty scores, accept/flag under both the
conservative classical rule and the final seed-std rule, true error,
wrong-stop flags, and cumulative cost. Descriptive checks from the
same recorded views (multi-Otsu estimates in
`results/per_region_v2_real_v2.csv`):

- Requesting SE-low after BSE-low reduced the classical error in
  **9/12** regions.
- The high-dwell pair (mean of SE-high/BSE-high multi-Otsu) would
  have beaten the classical SE-low estimate in only **2/12** regions.
- The mean of all four multi-Otsu views would have beaten the final
  hybrid estimate in **0/12** regions.

So the replay policy is: start BSE-low, request the cheap SE-low
view, estimate with the final hybrid, then accept or flag from
uncertainty — and do not buy high-dwell views, because on this data
they do not pay for their cost. The remaining failure is
calibration transfer across specimens (AsCast especially), not
image budget.
