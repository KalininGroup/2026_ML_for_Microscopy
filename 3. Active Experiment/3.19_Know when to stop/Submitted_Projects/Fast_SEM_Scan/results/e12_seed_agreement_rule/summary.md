# E12: seed-agreement stop rule, nothing fitted (post hoc)

Choices fixed before the run: `logs/e12_choices_before_run.md`. Post hoc: the per-field errors and E11's seed spreads had been seen, and τ = 2.5 pp was not pre-specified, so the τ sweep is the main result.

Rule (three outer models per fold, seeds 0, 1, 2): fast BSE, estimate = mean of the three fractions; accept if their range (max − min) ≤ τ, otherwise take the slow BSE. Then, per seed, the fused fast+slow fraction of the "always slow BSE (fused)" control; estimate = their mean; accept if their range ≤ τ, otherwise abstain. Same τ at both steps, no budget cap. Beam: dwell × pixels; a field that gets the slow scan pays fast + slow; raw beam = sum charged / sum of the fast scans. Three models read the same images, so beam is not tripled, but inference is three times one model.

## 12 held-out fields, τ = 2.5 pp, against earlier rows (BSE-only order, largest budget)

| Analysis | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans |
|---|---|---|---|---|---|---|
| **E12, τ = 2.5 pp (three seeds)** | 0 | 1.00 | 1.97 | 1.97 | 7.25 | 3 |
| always fast BSE, seeds 0 / 1 / 2 | 0 / 2 / 3 | 1.00 / 1.00 / 1.00 | 2.43 / 3.24 / 3.60 | 2.43 / 3.24 / 3.60 | 1.00 / 1.00 / 1.00 | 0 / 0 / 0 |
| always slow BSE (fused), seeds 0 / 1 / 2 | 0 / 0 / 0 | 1.00 / 1.00 / 1.00 | 1.47 / 1.58 / 1.53 | 1.47 / 1.58 / 1.53 | 26.00 / 26.00 / 26.00 | 12 / 12 / 12 |
| primary E4 (B100), seeds 0 / 1 / 2 | 0 / 0 / 0 | 1.00 / 0.92 / 0.92 | 1.86 / 2.13 / 1.83 | 1.86 / 2.39 / 2.08 | 7.25 / 7.25 / 9.33 | 3 / 3 / 4 |
| D2 (B100), seeds 0 / 1 / 2 | 0 / 1 / 2 | 1.00 / 1.00 / 1.00 | 1.86 / 2.51 / 2.82 | 1.86 / 2.51 / 2.82 | 7.25 / 3.08 / 3.08 | 3 / 1 / 1 |
| E11 two-step (sd ≤ 1.0 pp, E8 ensemble map) | 0 | 0.75 | 2.05 | 2.62 | 7.25 | 3 |
| always fast BSE, mean of 3 seeds | 2 | 1.00 | 3.00 | 3.00 | 1.00 | 0 |
| always slow BSE fused, mean of 3 seeds | 0 | 1.00 | 1.44 | 1.44 | 26.00 | 12 |

Earlier rows are recomputed from `results/e4_bse_low_bse_high`, `results/e4_seed{1,2}_bse_low_bse_high` and `results/e11_seed_spread_rule/main_fields.csv`, and checked against the values reported before. Errors use the starter's `summarize()` weighting (fields within a specimen, then specimens).

## 12 held-out fields: τ sweep (the main result)

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Accepted fast / after slow / abstained | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 0 | 0.75 | 1.75 | 2.06 | 9.33 | 4 | 8 / 1 / 3 | 2 |
| 1.5 | 0 | 0.75 | 1.75 | 2.06 | 9.33 | 4 | 8 / 1 / 3 | 2 |
| 2.0 | 0 | 0.92 | 1.97 | 2.05 | 7.25 | 3 | 9 / 2 / 1 | 3 |
| **2.5** | 0 | 1.00 | 1.97 | 1.97 | 7.25 | 3 | 9 / 3 / 0 | 3 |
| 3.0 | 0 | 1.00 | 1.97 | 1.97 | 7.25 | 3 | 9 / 3 / 0 | 3 |
| 3.5 | 0 | 1.00 | 1.97 | 1.97 | 7.25 | 3 | 9 / 3 / 0 | 3 |
| 4.0 | 0 | 1.00 | 1.97 | 1.97 | 7.25 | 3 | 9 / 3 / 0 | 3 |

How close the zero is (added by hand on 15 Dec after the run, from `main_fields_rows.csv`, `other_sem_fast_bse_rows.csv` and `inner_rows.csv`; not written by the script): the largest error among accepted fields is 4.69 pp at τ = 2.5 pp (and at every τ; Q980_9h_AC_Overview_Nital, fast scan), so "0 wrong accepts" holds by 0.31 pp, under 1 pp. On the inner rows the same rule makes 2 wrong accepts at every τ up to 3.0, from an error all three trainings share. On the other-microscope fast BSE images the largest accepted error is 4.94 pp for every τ up to 3.0 (files 602+601, VEGA3 XMH, Q980_9h_AC_Overview_Nital, after the slow scan).

## 12 held-out fields, per field, τ = 2.5 pp

| Specimen | Field | Fast range (pp) | Fast error (pp) | Decision | Fused range (pp) | Final error (pp) |
|---|---|---|---|---|---|---|
| AsCast | AsCast_Detail_Nital | 4.32 | +6.26 | accept_slow | 2.27 | +1.69 |
| AsCast | AsCast_Detail_Vilella | 1.81 | -4.04 | accept_fast | n/a | -4.04 |
| AsCast | AsCast_Overview_Nital | 6.83 | +1.97 | accept_slow | 1.64 | -1.20 |
| AsCast | AsCast_Overview_Vilella | 0.33 | +2.66 | accept_fast | n/a | +2.66 |
| Q980_0h_WC | Q980_0h_WC_Detail_Nital | 0.79 | +1.03 | accept_fast | n/a | +1.03 |
| Q980_0h_WC | Q980_0h_WC_Detail_Vilella | 0.26 | +0.30 | accept_fast | n/a | +0.30 |
| Q980_0h_WC | Q980_0h_WC_Overview_Nital | 0.65 | +1.95 | accept_fast | n/a | +1.95 |
| Q980_0h_WC | Q980_0h_WC_Overview_Vilella | 0.26 | +1.52 | accept_fast | n/a | +1.52 |
| Q980_9h_AC | Q980_9h_AC_Detail_Nital | 6.43 | -7.11 | accept_slow | 0.23 | +0.14 |
| Q980_9h_AC | Q980_9h_AC_Detail_Vilella | 0.03 | +0.42 | accept_fast | n/a | +0.42 |
| Q980_9h_AC | Q980_9h_AC_Overview_Nital | 0.26 | -4.69 | accept_fast | n/a | -4.69 |
| Q980_9h_AC | Q980_9h_AC_Overview_Vilella | 0.75 | -4.00 | accept_fast | n/a | -4.00 |

Per specimen, τ = 2.5 pp:

| Specimen | Fields | Accepted | Wrong accepts | Error, all (pp) | Error, accepted (pp) | Slow scans |
|---|---|---|---|---|---|---|
| AsCast | 4 | 4 | 0 | 2.40 | 2.40 | 2 |
| Q980_0h_WC | 4 | 4 | 0 | 1.20 | 1.20 | 0 |
| Q980_9h_AC | 4 | 4 | 0 | 2.31 | 2.31 | 1 |

## Near misses: accepted fields 3-5 pp off (the shared-error floor)

- τ = 1.0: Q980_9h_AC_Overview_Nital -4.69 pp (fast); Q980_9h_AC_Overview_Vilella -4.00 pp (fast)
- τ = 1.5: Q980_9h_AC_Overview_Nital -4.69 pp (fast); Q980_9h_AC_Overview_Vilella -4.00 pp (fast)
- τ = 2.0: AsCast_Detail_Vilella -4.04 pp (fast); Q980_9h_AC_Overview_Nital -4.69 pp (fast); Q980_9h_AC_Overview_Vilella -4.00 pp (fast)
- τ = 2.5: AsCast_Detail_Vilella -4.04 pp (fast); Q980_9h_AC_Overview_Nital -4.69 pp (fast); Q980_9h_AC_Overview_Vilella -4.00 pp (fast)
- τ = 3.0: AsCast_Detail_Vilella -4.04 pp (fast); Q980_9h_AC_Overview_Nital -4.69 pp (fast); Q980_9h_AC_Overview_Vilella -4.00 pp (fast)
- τ = 3.5: AsCast_Detail_Vilella -4.04 pp (fast); Q980_9h_AC_Overview_Nital -4.69 pp (fast); Q980_9h_AC_Overview_Vilella -4.00 pp (fast)
- τ = 4.0: AsCast_Detail_Vilella -4.04 pp (fast); Q980_9h_AC_Overview_Nital -4.69 pp (fast); Q980_9h_AC_Overview_Vilella -4.00 pp (fast)

## Other microscopes: fast BSE images, two-step rule (35 images, all with a slow BSE partner)

Plain mean over images, as E11. The slow image is the same field on the same instrument, same frame and crop; the fused fraction is computed per seed from the cached maps with the control's fusion.

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Accepted fast / after slow / abstained | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 0 | 0.54 | 5.12 | 1.87 | 8.67 | 20 | 15 / 4 / 16 | 5 |
| 1.5 | 0 | 0.60 | 5.12 | 2.01 | 7.89 | 18 | 17 / 4 / 14 | 7 |
| 2.0 | 0 | 0.69 | 5.14 | 2.09 | 7.55 | 17 | 18 / 6 / 11 | 9 |
| **2.5** | 0 | 0.77 | 5.13 | 2.03 | 7.21 | 16 | 19 / 8 / 8 | 9 |
| 3.0 | 0 | 0.77 | 5.19 | 2.10 | 6.88 | 15 | 20 / 7 / 8 | 9 |
| 3.5 | 2 | 0.83 | 5.18 | 2.39 | 6.54 | 14 | 21 / 8 / 6 | 9 |
| 4.0 | 3 | 0.83 | 5.24 | 2.46 | 5.86 | 12 | 23 / 6 / 6 | 9 |

Per instrument, τ = 2.5 pp:

| Instrument | Images | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam | Slow scans | Outside 5 pp (final estimate, all) |
|---|---|---|---|---|---|---|---|---|
| Helios G4 PFIB CXe | 12 | 0 | 1.00 | 1.37 | 1.37 | 4.33 | 2 | 0 |
| Zeiss Gemini | 12 | 0 | 0.58 | 3.92 | 2.37 | 6.17 | 8 | 3 |
| VEGA3 XMH | 11 | 0 | 0.73 | 10.57 | 2.73 | 18.05 | 6 | 3 |

Wrong accepts on the fast BSE images, every τ:
- τ = 1.0: none
- τ = 1.5: none
- τ = 2.0: none
- τ = 2.5: none
- τ = 3.0: none
- τ = 3.5: files 348+347 Zeiss Gemini AsCast_Detail_Vilella +5.21 pp (after slow, range 3.14 pp); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.73 pp (after slow, range 3.48 pp)
- τ = 4.0: files 348+347 Zeiss Gemini AsCast_Detail_Vilella +5.21 pp (after slow, range 3.14 pp); files 414+413 Zeiss Gemini Q980_9h_AC_Overview_Vilella -7.73 pp (after slow, range 3.48 pp); files 558+557 VEGA3 XMH AsCast_Detail_Nital +5.51 pp (fast, range 3.92 pp)

Fast-image failures (fast estimate > 5 pp off) on the other microscopes, τ = 2.5 pp:

- files 138+137, VEGA3 XMH, AsCast_Overview_Vilella: fast +15.29 pp, range 14.15 pp -> abstain (fused +8.27 pp, range 7.05 pp)
- files 142+141, VEGA3 XMH, AsCast_Detail_Vilella: fast +7.03 pp, range 11.11 pp -> abstain (fused +21.67 pp, range 9.77 pp)
- files 186+185, VEGA3 XMH, Q980_9h_AC_Overview_Vilella: fast +10.75 pp, range 13.84 pp -> accept_slow (fused -4.10 pp, range 1.75 pp)
- files 190+189, VEGA3 XMH, Q980_9h_AC_Detail_Vilella: fast +79.12 pp, range 4.42 pp -> abstain (fused +64.47 pp, range 23.41 pp)
- files 342+341, Zeiss Gemini, AsCast_Overview_Vilella: fast +34.90 pp, range 30.54 pp -> abstain (fused +11.83 pp, range 10.41 pp)
- files 348+347, Zeiss Gemini, AsCast_Detail_Vilella: fast +10.71 pp, range 4.08 pp -> abstain (fused +5.21 pp, range 3.14 pp)
- files 378+377, Zeiss Gemini, Q980_0h_WC_Overview_Vilella: fast +23.50 pp, range 31.70 pp -> accept_slow (fused +3.16 pp, range 1.10 pp)
- files 420+419, Zeiss Gemini, Q980_9h_AC_Detail_Vilella: fast -5.24 pp, range 18.92 pp -> abstain (fused -1.75 pp, range 5.70 pp)
- files 558+557, VEGA3 XMH, AsCast_Detail_Nital: fast +5.51 pp, range 3.92 pp -> accept_slow (fused -2.14 pp, range 2.16 pp)
- files 738+737, Zeiss Gemini, AsCast_Overview_Nital: fast +13.11 pp, range 17.47 pp -> abstain (fused +3.90 pp, range 7.61 pp)

## Other microscopes: each image on its own, step 1 only (E11's sets, for comparison with E11)

E11 (sd ≤ 1.0 pp) wrong accepts: fast BSE 0 of 35, all BSE 1 of 71, all detectors 9 of 189.

| τ (pp) | Set | Images | Outside 5 pp | Accepted within | Wrong accepts | Not accepted within | Not accepted outside | Coverage | Error all (pp) | Error accepted (pp) |
|---|---|---|---|---|---|---|---|---|---|---|
| 1.0 | fast BSE (35) | 35 | 10 | 15 | 0 | 10 | 10 | 0.43 | 7.37 | 1.94 |
| 1.0 | all BSE, fast and slow (71) | 71 | 16 | 36 | 1 | 19 | 15 | 0.52 | 5.62 | 1.74 |
| 1.0 | all detectors (189) | 189 | 55 | 94 | 2 | 40 | 53 | 0.51 | 5.98 | 1.19 |
| 1.5 | fast BSE (35) | 35 | 10 | 17 | 0 | 8 | 10 | 0.49 | 7.37 | 1.93 |
| 1.5 | all BSE, fast and slow (71) | 71 | 16 | 40 | 1 | 15 | 15 | 0.58 | 5.62 | 1.86 |
| 1.5 | all detectors (189) | 189 | 55 | 103 | 8 | 31 | 47 | 0.59 | 5.98 | 1.77 |
| 2.0 | fast BSE (35) | 35 | 10 | 18 | 0 | 7 | 10 | 0.51 | 7.37 | 2.00 |
| 2.0 | all BSE, fast and slow (71) | 71 | 16 | 43 | 1 | 12 | 15 | 0.62 | 5.62 | 1.83 |
| 2.0 | all detectors (189) | 189 | 55 | 107 | 9 | 27 | 46 | 0.61 | 5.98 | 1.79 |
| 2.5 | fast BSE (35) | 35 | 10 | 19 | 0 | 6 | 10 | 0.54 | 7.37 | 1.91 |
| 2.5 | all BSE, fast and slow (71) | 71 | 16 | 47 | 1 | 8 | 15 | 0.68 | 5.62 | 1.82 |
| 2.5 | all detectors (189) | 189 | 55 | 113 | 9 | 21 | 46 | 0.65 | 5.98 | 1.80 |
| 3.0 | fast BSE (35) | 35 | 10 | 20 | 0 | 5 | 10 | 0.57 | 7.37 | 1.92 |
| 3.0 | all BSE, fast and slow (71) | 71 | 16 | 49 | 2 | 6 | 14 | 0.72 | 5.62 | 1.90 |
| 3.0 | all detectors (189) | 189 | 55 | 116 | 14 | 18 | 41 | 0.69 | 5.98 | 2.02 |
| 3.5 | fast BSE (35) | 35 | 10 | 21 | 0 | 4 | 10 | 0.60 | 7.37 | 1.95 |
| 3.5 | all BSE, fast and slow (71) | 71 | 16 | 50 | 2 | 5 | 14 | 0.73 | 5.62 | 1.91 |
| 3.5 | all detectors (189) | 189 | 55 | 119 | 14 | 15 | 41 | 0.70 | 5.98 | 2.02 |
| 4.0 | fast BSE (35) | 35 | 10 | 22 | 1 | 3 | 9 | 0.66 | 7.37 | 2.17 |
| 4.0 | all BSE, fast and slow (71) | 71 | 16 | 51 | 4 | 4 | 12 | 0.77 | 5.62 | 2.08 |
| 4.0 | all detectors (189) | 189 | 55 | 120 | 19 | 14 | 36 | 0.74 | 5.98 | 2.16 |

## Inner cross-fit rows (24; inner models, seeds 0-2; description only)

Each training specimen's fields predicted by the inner model trained on the other training specimen. E11's inner spreads had been seen.

| τ (pp) | Wrong accepts | Coverage | Error, all (pp) | Error, accepted (pp) | Raw beam (x fast) | Slow scans | Accepted fast / after slow / abstained | Near misses (3-5 pp) |
|---|---|---|---|---|---|---|---|---|
| 1.0 | 2 | 0.62 | 2.58 | 1.96 | 14.54 | 13 | 11 / 4 / 9 | 1 |
| 1.5 | 2 | 0.67 | 2.59 | 1.96 | 13.50 | 12 | 12 / 4 / 8 | 1 |
| 2.0 | 2 | 0.79 | 2.65 | 2.06 | 12.46 | 11 | 13 / 6 / 5 | 2 |
| **2.5** | 2 | 0.79 | 2.67 | 2.08 | 10.38 | 9 | 15 / 4 / 5 | 2 |
| 3.0 | 2 | 0.83 | 2.74 | 2.17 | 9.33 | 8 | 16 / 4 / 4 | 2 |
| 3.5 | 3 | 0.88 | 2.74 | 2.38 | 9.33 | 8 | 16 / 5 / 3 | 2 |
| 4.0 | 3 | 0.88 | 2.72 | 2.36 | 8.29 | 7 | 17 / 4 / 3 | 2 |

Wrong accepts and near misses on inner rows, τ = 2.5 pp:
- outer_AsCast:Q980_9h_AC_Overview_Nital (inner_Q980_0h_WC): -5.26 pp, fast, WRONG ACCEPT
- outer_AsCast:Q980_9h_AC_Overview_Vilella (inner_Q980_0h_WC): -5.36 pp, fast, WRONG ACCEPT
- outer_Q980_0h_WC:AsCast_Detail_Vilella (inner_Q980_9h_AC): -4.36 pp, fast, near miss
- outer_Q980_0h_WC:AsCast_Overview_Nital (inner_Q980_9h_AC): -3.72 pp, after slow, near miss

## Files

- `main_fields_rows.csv`, `inner_rows.csv`, `other_sem_fast_bse_rows.csv`: one row per field and τ (per-seed fractions, ranges, decision, final estimate, error, costs).
- `other_sem_single_step_rows.csv`: each of the 189 images on its own, per τ.
- `sweep.csv`: every number of the sweep tables.
- `verify.md`: the independent recomputation of the 12-field numbers (`scripts/e12_verify.py`).
- Per-seed fusions, as in the control: 12 fields 36 pixel, 0 fraction_mean (alignment test failed); inner rows 71 pixel, 1 fraction_mean (alignment test failed); other-microscope pairs 104 pixel, 1 fraction_mean (alignment test failed).

---
Inputs (sha256): `results\e3\heldout.csv` 7225016b31b45058; `results\e3_seed1\heldout.csv` b8e6b5c437e090de; `results\e3_seed2\heldout.csv` 67137d69cef8dd10; `results\e3\calibration.csv` 93a677a96a5e58fd; `results\e3_seed1\calibration.csv` 720c3dce14d6c482; `results\e3_seed2\calibration.csv` ca55b2b8254ac710; `results\other_sem\roi_results.csv` d3ee9edcf596dc05.
Written 2026-12-15T12:05:40-05:00 by `scripts/e12_seed_agreement_rule.py`.
