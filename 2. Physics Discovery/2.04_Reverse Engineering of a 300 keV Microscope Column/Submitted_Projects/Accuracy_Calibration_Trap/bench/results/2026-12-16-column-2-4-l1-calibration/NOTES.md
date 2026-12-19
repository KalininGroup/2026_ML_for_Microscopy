# Challenge 2.4 · L1 calibration lock · 2026-12-16 JST

**Digital-twin disclosure (B-8).** All images, transfer maps and hidden truth come from the pinned EDMORE / emtwin ColumnOracle simulator. Transfer to physical Titan 300 or JEOL hardware remains untested.

[P-4] reference EDMORE column_oracle scorer and nominal geometry parity at commit 82263a15 (zero-acquisition check; real-column transfer unvalidated): internal_parity_only; gains are against an unvalidated reference

[P-7] control quarter_exposure_stress is reported only and does not block

## Calibration results

On `calibration_dev` 20–29, all four arms completed 10/10 columns each. For each arm, lock c at the nearest-rank 95th percentile of |error| / (2 × raw sigma), floored at 1, over 180 parameters. The table uses calibrated totals from `calibration_c_receipt.json`. The first aggregate table in `summary.md` uses raw totals.

| Frozen L1 arm | Mean calibrated total | Locked c | Leave-one-column-out c range | Mean calibrated counts (well / coarse / not) | Deployment |
| --- | ---: | ---: | --- | --- | --- |
| `nominal_design` | 0.432080 | 1.0 | [1.0000, 1.0000] | 0.0 / 0.0 / 18.0 | Baseline |
| `gauss_newton_fixed_sweep` | 0.885699 | 3.043584312930332 | [1.3984, 3.9533] | 11.8 / 3.3 / 2.9 | Pre-named fallback |
| `gauss_newton_static_fisher_order` | 0.898942 | 3.3190313754546352 | [2.3197, 3.3398] | 12.1 / 4.3 / 1.6 | **Selected default** |
| `gauss_newton_active_a_optimal` | 0.784744 | 23.835915690503903 | [3.7108, 25.3622] | 0.8 / 10.8 / 6.4 | Original default |

The active A-optimal fit on seed 29 completed without convergence. Its apparent basin trap remains in the analysis. The arm's full-sample c was 23.8359 and its leave-one-out c excluding that column was 3.7108. This sensitivity does not establish the cause of the failure.

Amendment 4 selects static Fisher order on these same ten columns. These are selection results, with no independent evidence of superiority. Gate H3 remains failed.

## Recorded run (B-7, B-10)

- Command: `python scripts/run_column_2_4.py --manifest manifest_l1_calibration_dev.json --seeds 20 21 22 23 24 25 26 27 28 29 --arms nominal_design gauss_newton_fixed_sweep gauss_newton_static_fisher_order gauss_newton_active_a_optimal --exposure-s 0.01 --numba-threads 4 --workers 10 --timeout-s 1800 --policy-path src/mic_agent/policies/column_inversion.py --expected-policy-sha256 08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f --freeze-record freeze_record_l1_ab861aa.json --gate-g1-reviewer member2 --gate-g1-approved-at 2026-12-16T04:40:00+09:00 --seed-order-rng 20261215 --out 2026-12-16-l1-calibration-dev`
- Commit: `ab861aa19e3c37389cfe73ad08980d8cdf8ced06`
- Policy SHA-256: `08ea919ba0ad0a9401add6d3580fd8c8ca379a6a4475047c82ad1b25b841594f` (`pinned=True`)
- Manifest SHA-256: `442442b95611a7937ba425be116546080556f6dccee29060a15c9a52fcc80f47`
- Receipt SHA-256 `31d3127021802ce46a8e60a1ee5e41a0cd6ed7a42936fe5c89e51fce2477433a`

The archive preserves `results.json`, `summary.md` and `calibration_c_receipt.json` byte for byte.
