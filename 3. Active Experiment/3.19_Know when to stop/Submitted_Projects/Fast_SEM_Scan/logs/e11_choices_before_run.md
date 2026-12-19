# E11 (fixed seed-spread threshold, tested on the other-microscope images): choices fixed before any E11 number

Written 2026-12-15 02:47 EST (2026-12-15 07:47 UTC). `results/e11_seed_spread_rule` did not exist. The per-seed fractions in `results/other_sem/roi_results.csv` have not been combined across seeds by anyone on the team: only its column names were read for this note (02:47 EST).

## Why

D2 and E8 show that a risk model fitted on 8 calibration fields of two specimens is not stable and does not transfer to the third specimen. The seed spread of the fraction is in the units of the measured quantity, so it can be compared with the tolerance directly, without any fitting.

## What had been seen

- Main data (12 fields, fast scan, three-seed ensemble, `logs/e8_choices_before_run.md`, "After the run"): seed spread 1.78 and 2.87 pp for the two fields outside 5 pp, 2.80 pp for one field within, at most 0.84 pp for the other nine. Any threshold between 0.84 and 1.78 pp separates the failures there, so on the main data the rule below is a description, not a test.
- Other-microscope images (`results/other_sem`, extension P2): the fast BSE error per instrument (1.55, 9.70, 13.59 pp), that one VEGA3 image is read as 95.5-99.9 % carbide, and rank correlations of test-time spread, uncertain share and threshold sensitivity with error. The seed spread on these images has not been looked at.

## Fixed choices

- Estimate for an image: the mean of the three seeds' fractions (seeds 0, 1, 2 of the fold's outer model). Error: |estimate - reference| in pp; outside means above 5 pp.
- Rule: accept if the standard deviation (population, over the three seeds) of the fraction is at most 1.0 pp, one fifth of the tolerance; otherwise do not accept. One threshold; no other value is tried. The full list of spreads and errors is written to a CSV so that the dependence on the threshold can be seen, but only 1.0 pp is reported as the rule.
- Test set: all 189 other-microscope images; the fast BSE images are reported as their own group, and counts are also given per instrument, detector and dwell category. Counted: accepted within, accepted outside (wrong accept), not accepted within, not accepted outside; beside "accept everything".
- Main data: the same counts for the ensemble at `bse_low` and at `bse_low+bse_high` are listed as description only.
- Status: post hoc exploration; the other-microscope images show the same fields with the same labels, so this tests a new instrument, not a new specimen. Reported whatever it shows. The other-microscope extension itself is proposal P2 and is not in the Deviations section.

## After the run (added 2026-12-15 02:48 EST)

Computed once at 02:48 EST by `scripts/e11_seed_spread_rule.py` -> `results/e11_seed_spread_rule/`. This note was a local file when the computation ran; it was committed afterwards.

- Fast BSE images on the three other microscopes (35 images, 10 outside 5 pp): all 10 not accepted, no wrong accept; 19 accepted within 5 pp (mean error 1.91 pp, against 7.37 pp for all 35), 6 within 5 pp not accepted. The spreads of the 10 failures are 1.63 pp or more; the accepted images are at 0.90 pp or less. The VEGA3 image read as 95-100 % carbide (file 190) has a spread of 2.08 pp and is not accepted.
- All BSE images, fast and slow (71): 15 of 16 failures not accepted; the one wrong accept is Q980_9h_AC_Overview_Vilella on the Zeiss, slow scan, -5.88 pp, spread 0.16 pp.
- All 189 images: 46 of 55 failures not accepted, 9 wrong accepts, 8 of them on SE or InLens images, all 8 of the as-cast specimen; mean error of the accepted images 1.80 pp, of all images 5.98 pp; 64 % accepted.
- Reading: disagreement between three trainings marks images on which the trainings diverge, including a new instrument; it does not mark an error that all three trainings share (SE-type contrast on the as-cast specimen, the under-call on the Q980_9h_AC Overview fields).
- Then, as description only (02:49 EST), the same rule as a two-step stop rule on the main data (three-seed ensemble; fast BSE, then slow BSE where the fast spread is above 1.0 pp, then abstain where the fused spread is still above 1.0 pp): 9 fields accepted at the fast scan, all within 5 pp; the 3 others (AsCast_Detail_Nital +6.51 pp, AsCast_Overview_Nital +1.40 pp, Q980_9h_AC_Detail_Nital -6.20 pp at the fast scan) get a slow scan and are then abstained, with fused spreads of 1.46-1.68 pp although their fused errors are 0.14-1.98 pp. No wrong accept, coverage 0.75, forced-answer error 2.05 pp, raw beam 7.25 x. The threshold was chosen after the main-data spreads had been seen, so these main-data counts are not a test.

## Correction to "What had been seen" (added 2026-12-15 02:50 EST)

The list above is incomplete. At 02:46 EST, in the same check that printed the 12 held-out spreads, the seed spreads and errors of the 24 cross-fitted fast-scan rows of the inner ensembles (`results/e8_ensemble/e3/calibration.csv`) were printed too, before the 1.0 pp threshold was written down. They therefore cannot serve as a test of the threshold either. As description: of those 24 rows, 8 are outside 5 pp; 6 of them have a spread of 2.00 pp or more, and the other 2 (Q980_9h_AC_Overview_Nital -5.19 pp, spread 0.30 pp; Q980_9h_AC_Overview_Vilella -5.39 pp, spread 0.19 pp, both read by the inner models of Q980_0h_WC) would be accepted. The other-microscope seed spreads had not been computed or seen by then; that statement stands.
