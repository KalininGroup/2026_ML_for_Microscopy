# E8 (seed ensemble; post hoc extension, proposal P3): choices fixed before any ensemble number exists

Written 2026-12-15 01:49 EST (2026-12-15 06:49 UTC). No ensemble of seeds has been formed or scored. The D2 replication (`results/e3_seed*`, `results/e4_seed*`) had not been run; four of the six inner models of seeds 1 and 2 were not finished. Neal's instruction of 01:45 EST: keep looking for ways to improve the stop rule, record and label what is tried.

## Why

E6 and E7 showed two kinds of fast-scan error. One kind changes between training runs and lies away from label edges (two Detail Nital fields; all five fast-scan failures above 5 pp are of this kind and occur on seeds 1 and 2). Three trainings of the same model on the same data are already on disk for every fold, and running three models on one image costs computing time, not beam time. Published comparisons of failure detectors for segmentation find the agreement between the members of a seed ensemble (pairwise Dice, Roy et al. 2019) a simple and strong detector (Zenk et al., arXiv:2406.03323; Kirscher et al., arXiv:2605.18329, on seed ensembles against cross-validation ensembles).

## What had been seen (this is why E8 is post hoc and cannot count as a test)

- On 14 Dec, 19:31 EST, the rank correlation between the seed spread of the `bse_low` fraction and its held-out error was computed: 0.63 (`logs/held_out_looks_review_2026-12-14.md`). For that reason seed spread was excluded from the E3 features. E8 uses it knowingly.
- E1, the seed spread, E2, E3, E4 (both orders), E6, E7: which fields fail on which seed is known.
- So E8 is an exploratory result on the same three specimens. Only a new specimen could confirm it.

## Fixed choices

- Members: the three training seeds (0, 1, 2) of one fold, same data and settings. Ensemble map of a view = mean of the three seeds' cached probability maps (each already the mean over 8 test-time transforms). Fraction, fusion across views (preregistration section 5) and all map features are computed on the ensemble maps, exactly as for one seed.
- `tta_spread` of the ensemble: mean over the three seeds of the per-seed value.
- Two new selectable features, both image-only:
  - `seed_frac_spread`: standard deviation (same convention as `tta_spread`) over the seeds of the single-seed fraction mean(p > 0.5) of a view, averaged over the views of the state.
  - `seed_pair_dice`: mean over the seed pairs of the Dice overlap of their masks (p > 0.5) of a view, averaged over the views of the state; 1 if both masks are empty.
- Calibration as in E3: per outer fold, the 8 cross-fitted fields of the two training specimens, now predicted by the inner ensembles (inner seeds 0, 1, 2).
- Candidates: the E3 selectable features plus the two new ones, every single feature and every pair; same selection rule (leave-one-field-out), fallbacks, ties (the new features come last in the fixed order), ridge form, tolerance 5 pp.
- Stop rule: both orders (`bse_low -> se_low -> bse_high` and `bse_low -> bse_high`), same budgets and controls as E4, all controls on the ensemble segmenter.
- Sensitivity: the three two-seed ensembles {0,1}, {0,2}, {1,2}, same procedure, reported as a range. One run each; no rerun with other settings.
- Existing files in `src/ours/` are not edited (the D2 runs and the recorded code hashes depend on them). New code goes in new files. Before the real run, the new path with one member (seed 0) and the new features switched off must reproduce `results/e3` and `results/e4*` for seed 0 exactly.
- Order of work: D2 is run first on the unchanged code. E8 is run after it, with the choices above whatever D2 shows.

## What is reported

For the three-seed ensemble and the range over the two-seed ensembles: fast-scan error of the ensemble (`always_low`), the model each fold chose, the stage-1 2 x 2, and for both orders at the largest budget wrong accepts, coverage, forced-answer error, raw beam ratio, number of slow scans; beside the single-seed numbers (primary and D2). Reported whatever it shows, as a post hoc extension. It does not replace the primary analysis or the headline unless Neal decides so after reading it.

## Addendum, 2026-12-15 01:50 EST (2026-12-15 06:50 UTC) (still before any ensemble has been formed or scored; D2 not yet run)

A second variant, E8b, is added to answer one weakness directly: each fold picks its model among 16 to 28 candidates (more with the two new features) on 8 points, and that selection may be unstable.

- E8b uses no selection. At every fold and every state the risk model is the ridge on `seed_frac_spread` alone (same ridge form, fitted on the fold's 8 cross-fitted fields). Reason for this feature, fixed now: it is the seed disagreement expressed in the units of the measured quantity (fraction), the direct analogue for a fraction of the ensemble-agreement score that the literature finds robust for overlap.
- Same ensembles (three seeds; the three two-seed ensembles as sensitivity), same orders, tolerance, budgets and controls. Reported beside E8 whatever it shows.
- Further literature noted at this time, no change to any choice: small-sample selection and shrinkage are unstable (Riley et al. 2021, doi:10.1016/j.jclinepi.2020.12.005; Heinze et al. 2018, doi:10.1002/bimj.201700067).

## After the run (added 2026-12-15 02:47 EST, 2026-12-15 07:47 UTC)

- Code: `src/ours/ensemble.py` (new file; no existing file in `src/ours/` was edited, all 14 hashes unchanged). Before the real run, a one-member ensemble of seed 0 with the new features switched off reproduced `results/e3` and both `results/e4*` folders for seed 0 with largest difference 0 (only the seed label differs). Full suite 237 passed.
- Run once, 02:43-02:46 EST: three-seed ensemble, E8 (`results/e8_ensemble/`) and E8b (`results/e8b_fixed/`); the three two-seed ensembles followed (`results/e8_ensemble_pairs/`, `results/e8b_fixed_pairs/`).
- First reading: the ensemble's fast-scan error is 2.94 pp with 2 fields outside 5 pp (AsCast_Detail_Nital +6.51 pp, Q980_9h_AC_Detail_Nital -6.20 pp). In both orders, with selection (E8) and without (E8b), the check rejects Q980_9h_AC_Detail_Nital and accepts AsCast_Detail_Nital at the fast scan (predicted 0.00 pp in E8, 1.01 pp in E8b): 1 wrong accept, coverage 1.00, forced-answer error 2.44 pp (BSE-only order, 3.08 x beam). The ensemble does not remove the as-cast failure. In the as-cast fold the calibration fields with the largest errors (the two Q980_9h_AC Overview fields, -5.2 and -5.4 pp) have small seed spread (0.2-0.3 pp), so the fitted model does not treat a large spread as a warning.
- Checks: the separately written verifier reproduces estimates, errors, the seven original features except `tta_spread`, all 258 shared candidate scores, every stop-rule decision and the summary numbers; it does not know the ensemble definition of `tta_spread` or the two seed features, which were recomputed from the three seeds' maps for the 12 fast-scan held-out rows in a separate check (largest difference 0).
- Seen in that check (a look at held-out data, recorded here before the next choice): the held-out seed spread of the fast-scan fraction is 1.78 and 2.87 pp for the two fields outside 5 pp, 2.80 pp for AsCast_Overview_Nital (within), and at most 0.84 pp for the other nine fields.
- Two-seed ensembles (added 2026-12-15 02:51 EST; runs finished 02:51 EST; `results/e8_ensemble_pairs/`, `results/e8b_fixed_pairs/`), BSE-only order, largest budget, for seeds {0,1} / {0,2} / {1,2}: fast-scan error of the ensemble 2.63 / 2.87 / 3.48 pp with 1 / 2 / 2 fields outside 5 pp; always-slow 1.54 / 1.35 / 1.46 pp. E8 (with selection): 1 wrong accept in each (AsCast_Detail_Nital, +6.17 / +6.50 / +6.77 pp), forced-answer error 2.28 / 2.45 / 2.70 pp at 3.08 x beam. E8b (no selection, seed spread alone): 1 / 0 / 2 wrong accepts, 2.28 / 1.98 / 3.48 pp at 3.08 / 7.25 / 1.00 x beam; with seeds {1,2} the fitted model accepts every field at the fast scan, including Q980_9h_AC_Detail_Nital at -9.45 pp. So the ensemble result does not depend on which seeds are used, and fitting the risk model on 8 fields is unstable even with a single fixed feature.
