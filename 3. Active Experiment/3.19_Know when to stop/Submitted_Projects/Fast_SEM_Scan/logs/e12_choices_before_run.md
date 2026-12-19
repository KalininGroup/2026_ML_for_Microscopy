# E12 (seed-agreement stop rule, nothing fitted; post hoc): choices fixed before any E12 number

Written 2026-12-15 12:00 EST (2026-12-15 17:00 UTC). No E12 number has been computed: no seed range, no mean over seeds, no accept decision. `results/e12_seed_agreement_rule` does not exist. The rule, the sweep and the order of work below were given in Neal's approved brief before anything was looked at for E12.

## What had been seen (why this is post hoc)

- The per-field, per-seed errors of the outer models on the 12 held-out fields, single views, were printed at 19:34 EST on 14 Dec (`logs/held_out_looks_review_2026-12-14.md`).
- E3, E4, D2, E8, E9 and E11 had all been run and read, including the per-seed fused (`bse_low+bse_high`) results of the "always slow BSE (fused)" control.
- E11's seed spreads (population standard deviation) had been seen on the 12 fields, on the 24 inner cross-fit fast-scan rows and on all 189 other-microscope images, with E11's accept counts at 1.0 pp (`logs/e11_choices_before_run.md`, `results/e11_seed_spread_rule/`).
- `Research_StopRule_Fixes_2026-12-15.md` section 0 had been read: every fast-scan field with a seed spread above 1 pp is a Nital field; the Q980_9h_AC Overview under-call is shared by all seeds and both dwells; a range threshold of 2.5 pp was written "for example" in `Research_ML_Methods_2026-12-14.md` (local file, 14 Dec 23:47 EST, no public timestamp).
- While preparing this note (about 11:55 EST today) I printed the per-seed estimates and signed errors in `results/e3/heldout.csv` for the states `bse_low` and `bse_low+bse_high` on the 12 fields (36 values each). These are the same numbers seen before; they were not combined across seeds, but a seed range could be read off them by eye. Nothing below was changed after that print; the rule and sweep come from the brief.
- So τ = 2.5 pp is a named value, not a pre-specified one. **The τ sweep is the main result; τ = 2.5 pp is one point on it.**

## The rule (three outer models per fold, seeds 0, 1, 2; nothing fitted)

1. Fast BSE (`bse_low`). Estimate = mean of the three seeds' fractions. Range R = max − min of the three fractions, in pp. If R ≤ τ: accept. Otherwise request `bse_high`.
2. After `bse_high`. Per seed, the fused `bse_low`+`bse_high` fraction exactly as in the "always slow BSE (fused)" control (E2/E3 state `bse_low+bse_high`, `src/ours/fuse.py` `fuse_views` with `bse_low` as reference: NCC alignment within ±32 px, peak ≥ 0.3, per-pixel mean of the two maps, fraction of p > 0.5; if the alignment test fails, mean of the two per-view fractions). Estimate = mean over seeds of the three fused fractions. If the range of the three fused fractions ≤ τ: accept; otherwise abstain.
- Same τ at both steps; "≤" is inclusive.
- The fused estimator is fixed. There is no inner-fold choice between slow-only and fused (the research note's v2a proposed one; it is dropped). The spot check (v2b) is dropped and not built.
- No budget cap: every field whose fast range is above τ gets the slow scan (compare with the largest budget level, B100, of E4).

## Sweep

τ ∈ {1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0} pp. Every value is reported; none is selected. The table marks τ = 2.5 pp as the named value only.

## Costs

- Beam: one fast view costs dwell × crop pixels (the starter's Replay proxy). A field that gets the slow scan pays fast + slow, whether it is then accepted or abstained. The three models read the same images, so beam is not multiplied by three; inference is three times one model (stated in the summary).
- Raw beam = sum of the cost charged over the fields of a set / sum of their fast-view costs (as `scripts/fig_error_cost_raw.py` and the morning report), quoted as a raw ratio. Number of slow scans reported.

## Metrics, per set and per τ

Wrong accepts (accepted and error > 5 pp), coverage, error over all fields (forced answer: each field's final estimate, abstained fields included at their fused estimate), error over accepted fields, raw beam, slow scans; also accepted at step 1, accepted at step 2, abstained. Near misses: accepted fields with 3 < error ≤ 5 pp (the shared-error floor). Error of an estimate = |estimate − reference fraction| × 100.
- 12 main fields and inner rows: the starter's `summarize()` weighting (fields within a specimen, then specimens), as E4. For inner rows the specimen is the calibration specimen.
- Other-microscope images: plain mean over images, as E11.

## Data sets, run in this order, each once

(a) **Inner cross-fit rows.** 24 rows: each fold's 8 calibration fields, each predicted by the inner model trained on the other training specimen; seeds 0, 1, 2 of that inner model from `results/e3/calibration.csv` (inner seed 0), `results/e3_seed1/calibration.csv` and `results/e3_seed2/calibration.csv`, states `bse_low` and `bse_low+bse_high` (the fused state was computed by the same E3 code as the outer control). Cached; no GPU. Description only: E11's inner spreads were seen.

(b) **Other-microscope images** (`results/other_sem/roi_results.csv`, the E11 image sets).
- Main: the 35 fast BSE images (Helios G4 12, Zeiss Gemini 12, VEGA3 11). Each has a slow BSE image of the same field on the same instrument with the same frame and crop (checked from metadata only: file ids, frame shape, crop position), so step 2 applies to all 35. The fused fraction per seed is computed from the cached maps `cache/other_sem/<sem>/seed<k>/<file_id>.npy` with `fuse.fuse_views` as above, fast image as reference; its error is taken against the fast image's reference fraction (same crop). Beam: dwell × 1024² per image, with each instrument's own dwells. If a pair is missing anything, that image abstains after step 1 (should not happen).
- For comparison with E11's other two sets: the 71 BSE images (fast and slow) and all 189 images, each image on its own with step 1 only (accept if its three-seed range ≤ τ, else not accepted), as E11 treated them.
- Reported per instrument as well as pooled.

(c) **The 12 main fields**, BSE-only order (`bse_low` then `bse_high`), per-seed estimates from `results/e3/heldout.csv` (outer seeds 0, 1, 2; the estimates do not depend on the risk models, and the script stops if `results/e3_seed1` or `results/e3_seed2` disagree). Per-field rows written to CSV; per-field and per-specimen tables at τ = 2.5 pp and the sweep.

Comparison rows, recomputed from the repository files and checked against the morning report: always fast BSE, always slow BSE (fused) and the primary stop rule at B100 (`results/e4_bse_low_bse_high`, seeds 0, 1, 2); D2 at B100 (seed 0 from the primary run, seeds 1 and 2 from `results/e4_seed{1,2}_bse_low_bse_high`); E11's two-step description (`logs/e11_choices_before_run.md`, "After the run", from `results/e11_seed_spread_rule/main_fields.csv`). Also two like-for-like controls with the same three-seed mean: always fast BSE and always slow BSE fused.

## Check

A second short script reads only the saved per-field rows of the 12 fields and recomputes, with plain pandas, the headline numbers (τ = 2.5 pp and the full sweep). Both must match exactly.

## Status

Post hoc exploration; reported whatever it shows. It changes no preregistered analysis and does not replace the primary analysis, D2 or E11. Errors shared by all three trainings and both dwells (the Q980_9h_AC Overview under-call) are invisible to this rule; the near-miss list shows how close they come.

## After the run (added 2026-12-15 12:15 EST)

Computed once at 12:05 EST by `scripts/e12_seed_agreement_rule.py` -> `results/e12_seed_agreement_rule/`, sets in the order (a), (b), (c). Before applying the rule the script checked that the control's fusion, called as in E12, reproduces all 36 per-seed fused estimates of `results/e3`, and that the 13 earlier comparison rows recomputed from the repository match the values reported before; both passed. The inner rows needed no GPU (cached estimates in the three `calibration.csv` files). After all files had been written, the final console print failed on the τ character (Windows cp1252 console); the print was then fixed (`sys.stdout.reconfigure(errors="replace")`), and nothing was recomputed. The rule was run once.

- 12 fields, τ = 2.5 pp: no wrong accept, coverage 1.00, forced-answer error 1.97 pp, raw beam 7.25 x, 3 slow scans (AsCast_Detail_Nital, AsCast_Overview_Nital, Q980_9h_AC_Detail_Nital; all three accepted after the slow scan within 1.7 pp). Sweep 1.0-4.0 pp: no wrong accept at any τ; coverage 0.75 at τ ≤ 1.5, 0.92 at 2.0, 1.00 from 2.5; nothing changes between 2.5 and 4.0.
- Near misses on the 12 fields (accepted 3-5 pp off), at the fast scan: Q980_9h_AC_Overview_Nital −4.69, AsCast_Detail_Vilella −4.04 (from τ = 2.0), Q980_9h_AC_Overview_Vilella −4.00 pp.
- Other microscopes, 35 fast BSE images, two-step: no wrong accept for τ ≤ 3.0; 2 at 3.5 and 3 at 4.0. At 2.5: coverage 0.77, 16 slow scans, raw beam 7.21 x; 7 of the 10 fast-scan failures abstained and 3 accepted after the slow scan within 5 pp; 9 near misses among 27 accepted. Single image, step 1 only, at 2.5: 0 of 35, 1 of 71, 9 of 189 wrong accepts, the same counts as E11.
- Inner rows: 2 wrong accepts at every τ (the shared Q980_9h_AC Overview under-call, −5.26 and −5.36 pp), 3 from τ = 3.5.
- `scripts/e12_verify.py` (plain pandas, reads only `main_fields_rows.csv`): decisions and integers identical, floats identical at 2 decimals, largest difference 8.9e-16.
