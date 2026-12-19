---
id: T033
title: "Combiner depth 3 and the comparison of all variants, then the key once"
owner: max
status: done
branch: max/T033-depth3
depends: [T013, T031]
---

## Goal
Find out whether a deeper combiner (depth 3) and the v2 copies help, judged only on held-out copies and exam damages,
and choose the submitted variant by a rule written down before any key or GT run. Then run the key and GT once on
every variant and report them all as proof-of-concept tryouts.

## Done when
- `scripts/combine_scores.py fit` takes `--param name=value` (any `HistGradientBoostingClassifier` setting) and writes
  to `$RESULTS_DIR/max/combiner/<dataset>_<variant>/` (variant names: `d2_v1` = today's model, `d3_v1`, `d2_v2`, `d3_v2`).
- Fit time measured per dataset and depth.
- One table per dataset: original above its broken copies on held-out groups, leave-one-damage-out (seen and unseen),
  exam damages (T031, `combine_checks.pair_accuracy`), the near-tie rate, and equal ranks as the baseline.
- **Before the key or GT:** the selection rule and the chosen variant per dataset written here and committed. Proposed
  rule: highest mean over exam damages; ties go to the simpler model (equal ranks < d2 < d3).
- Then, once: `key.csv` for FIB-SEM (pick accuracy with its spread over look-alike groups, against chance 25%,
  agreement 28-36%, equal ranks, and sam's 82% as a reference only) and `scripts/evaluate.py` for 3D, on all variants.
  Nothing is tuned after it.

## Before starting (added 2026-12-17, after T025, T027 and T029 were merged)
This worktree is at 0e2622c: T025 (PRs #8, #9), T027 (#12) and T029 (#13) are in main. T031 starts at the same time.

What can run now and what waits:
- Now: `--param` in `combine_scores.py`, fit times, and `d3_v1` with its table (held-out groups, leave-one-damage-out,
  near ties, equal ranks). `d2_v1` already exists in `$RESULTS_DIR/max/combiner/<dataset>/` (T013, frozen).
- Waits for T031: `d2_v2`, `d3_v2`, the exam-damage columns, the selection rule applied, and the key and GT run.
  Write the selection rule and commit it before T031's tables arrive, so it cannot be fitted to them.

Plug into `scripts/deliverables.py` (T025) rather than writing a second tool: its `METHODS` table holds the methods
per dataset, so a chosen variant becomes one more entry there.

Things to know when comparing v1 and v2:
- The cryo-ET `merge_vesicles` damage changed between v1 and v2 (T027, commit 4b4530d: only nearby vesicles that
  share a slice; the merge happens in 332 of 336 copies instead of 313). Leave-one-damage-out on `merge_vesicles` is
  not like for like between v1 and v2: say so in the table.
- Several new v2 cryo-ET features follow prediction size within a tomogram (`fit_fail_share` rho -0.83,
  `oversized_share` -0.73), and `fit_fail_share` is mostly T019's `wrong_share` again (-0.78). Depth 3 has more room
  to learn size: report feature importance per variant, and watch for size-linked features rising to the top.
- `missed_ring_mass` orders predictions like `vesicle_recall` inside each tomogram (median rho 1.00). It cannot change
  a per-tomogram ranking, so a gain from it can only show in scores compared across tomograms.
- T025 found that the two methods per dataset pick the same prediction in only 12 of 47 cryo-ET ROIs, 13 of 20
  placenta and 126 of 169 FIB-SEM images. Report the same count between variants.

Threads: T031, T035 and T037 run at the same time. Keep this task to 6. `HistGradientBoostingClassifier` uses every
core through OpenMP unless told otherwise, so set `OMP_NUM_THREADS=6` before `uv run` (along with `RESULTS_DIR`,
`DATA_DIR` and `HACK_USER`, which this shell may not see).

## Selection rule (written 2026-12-17, before any exam damage, v2 table, key or GT result was seen)
Settings, fixed here and not changed later:
- `d2` = `combine.DEFAULTS` (`max_depth=2, max_leaf_nodes=6`); `d3` = the same with `max_depth=3, max_leaf_nodes=8`.
- `v1` = the T015 copies (`training/<dataset>_copies_v1.parquet`, hash equal to the frozen T013 models); `v2` = T031's.
- Near tie = the two best scores of an image or volume differ by less than 0.01 (exact tie: less than 1e-6).

Rule, applied per dataset by `scripts/compare_variants.py` (`select`):
1. Candidates in simplicity order: `equal_rank_v1` < `equal_rank_v2` < `d2_v1` < `d2_v2` < `d3_v1` < `d3_v2`.
2. Measure: held-out pair accuracy on the exam damages (T031, never in training): per fold of held-out groups, the
   mean over exam damages, each exam damage weighted the same; then the mean over folds.
3. Start with the simplest candidate. Going up the order, a candidate replaces the current choice only if its mean
   is higher by more than one standard error of the difference over folds (paired when both use the same folds,
   otherwise `sqrt(se_a^2 + se_b^2)`). Otherwise the current choice stays.
4. If a dataset has no exam damages, the same rule on the unseen leave-one-damage-out pair accuracy (label damages
   only; equal ranks cannot take part, as they have no such run).
5. The chosen variant per dataset is written below and committed before the key and GT run. The key and GT then run
   once on every variant; nothing is tuned or re-chosen after.

Chosen variant per dataset (by the rule above, before any key or GT run):
- placenta: **equal_rank_v2** (2026-12-17, exam tables of T031). See "Placenta exam results" below.
- FIB-SEM: **d2_v1** (2026-12-17, exam tables of T031), i.e. the frozen T013 combiner already in the backup (T025).
  See "FIB-SEM exam results" below.
- cryo-ET: **d2_v2** (2026-12-17 21:10, exam tables of T031). See "Cryo-ET exam results" below.

Two changes made after the rule was written and before any exam number was seen (the rule was not yet committed;
its text is unchanged):
- `exam` fills a column a v1 model reads from its renamed v2 twin (`frag_share = -ctx_frag_share`, exact on all 200
  placenta originals), and stops if any model column is still missing; otherwise v1 models would score it as NaN.
- On exam damages the difference between two variants is always paired, because `exam` fixes the folds by group name
  for every variant (`exam_folds`); leave-one-damage-out stays paired only for variants of the same copies table.

## Phase 1 results (v1 copies only, 2026-12-17; no key, no GT)
Code: `combine_scores.py fit/score --variant`, `fit --param`, `fit_time.json`, and `exam` (ready for T031);
`scripts/compare_variants.py` writes `combiner/compare_<dataset>*.csv` and `compare.md`. v1 tables snapshotted as
`training/<dataset>_copies_v1.parquet` (hash equal to the frozen models). The refit `d2_v1` reproduces the frozen
`combiner/<dataset>/scores.parquet` exactly on all three datasets; FIB-SEM `d2_v1` vs equal ranks agree on 126/169
picks, as in T025.

| dataset | method | held-out pair acc (SE) | unseen LODO | seen - unseen | near ties | exact ties | final fit s |
|---|---|---|---|---|---|---|---|
| fibsem | equal_rank_v1 | 0.856 (0.015) | | | 0.29 | 0.00 | |
| fibsem | d2_v1 | 0.977 (0.002) | 0.793 | 0.092 | 0.53 | 0.41 | 1.6 |
| fibsem | d3_v1 | 0.977 (0.001) | 0.785 | 0.100 | 0.45 | 0.33 | 0.9 |
| cryoet | equal_rank_v1 | 0.660 (0.031) | | | 0.32 | 0.00 | |
| cryoet | d2_v1 | 0.957 (0.004) | 0.771 | 0.066 | 0.81 | 0.66 | 0.3 |
| cryoet | d3_v1 | 0.964 (0.003) | 0.793 | 0.066 | 0.72 | 0.38 | 0.4 |
| placenta | equal_rank_v1 | 0.671 (0.030) | | | 0.25 | 0.00 | |
| placenta | d2_v1 | 0.943 (0.002) | 0.810 | 0.055 | 0.50 | 0.15 | 0.2 |
| placenta | d3_v1 | 0.940 (0.005) | 0.810 | 0.052 | 0.40 | 0.10 | 0.2 |

- Rule on unseen leave-one-damage-out (provisional, the exam damages decide): FIB-SEM d2_v1 (d3 -0.009, SE 0.008),
  cryo-ET d3_v1 (+0.022, SE 0.005), placenta d2_v1 (+0.000, SE 0.004).
- Same top-1, d2_v1 vs d3_v1: FIB-SEM 154/169, cryo-ET 36/47, placenta 16/20.
- Depth 3 does not widen the seen-unseen gap. FIB-SEM `bg_in_lamella` unseen drops from 0.50 to 0.23 with depth 3;
  cryo-ET `remove_vesicle` stays below chance (0.42, 0.36) and `merge_vesicles` at 0.52 (v1 merge, not like for like).
- Top importances barely move; placenta leans on size context (`ctx_n_objects`, `ctx_obj_size_cv`) in both depths.
- Fit time is not a constraint: the final fit takes under 2 s; the whole command with its checks takes 0.5-7 min
  (6 threads, other sessions running, so timings are rough).

## Placenta exam results (2026-12-17; v2 and exam tables from T031; no key, no GT)
Exam damages: `boundary_jitter` and `class_dropped`, 392 copies each, 20 groups in 5 folds fixed by group name.
v2 fits ran with `OMP_NUM_THREADS=2`.

| method | held-out pair acc | unseen LODO | exam: jitter | exam: class dropped | exam mean (SE) | near ties |
|---|---|---|---|---|---|---|
| equal_rank_v1 | 0.671 | | 0.906 | 0.305 | 0.606 (0.011) | 0.25 |
| equal_rank_v2 | 0.698 | | 0.905 | 0.365 | 0.636 (0.009) | 0.20 |
| d2_v1 | 0.943 | 0.810 | 0.749 | 0.521 | 0.635 (0.018) | 0.50 |
| d2_v2 | 0.945 | 0.796 | 0.512 | 0.581 | 0.547 (0.032) | 0.25 |
| d3_v1 | 0.940 | 0.810 | 0.738 | 0.546 | 0.642 (0.012) | 0.40 |
| d3_v2 | 0.918 | 0.795 | 0.492 | 0.608 | 0.550 (0.034) | 0.25 |

- Rule: equal_rank_v2 beats equal_rank_v1 (+0.030, SE 0.005); no combiner beats it by more than one SE (d2_v1
  -0.001, SE 0.015; d3_v1 +0.007, SE 0.015; d2_v2 -0.089, SE 0.038; d3_v2 -0.085, SE 0.038). Choice: equal_rank_v2.
- The exam mean is close between equal_rank_v2, d2_v1 and d3_v1, for different reasons: equal ranks catch the jitter
  (0.90) and miss class dropped (below chance, 0.37); the v1 combiners are in between on both.
- `class_dropped` (objects of a region removed) moves no placenta feature by more than 0.2 IQR: no method has a
  signal for it. Every method is near or below chance there.
- The v2 combiners lose on `boundary_jitter` (0.49-0.51 against 0.74-0.75 for v1). Likely cause: jitter raises
  `ctx_frag_share` by a median of 0.47 IQR, and the v2 models lean on it (importance 0.11-0.16) as context, with no
  monotone constraint. The move to context did help unseen `dilate` (0.53 to 0.64), and `speckle` fell (0.92 to 0.64).
- Depth 3 against depth 2: no difference on either copies version (within one SE).
- Same top-1, equal_rank_v2 against d2_v1 (today's placenta combiner): 7/20.

## FIB-SEM exam results (2026-12-17; v2 and exam tables from T031; no key, no GT)
Exam damages: `boundary_jitter` (1352 copies), `class_dropped_gis` and `class_dropped_vacuum` (676 each), 74 groups in
5 folds fixed by group name. v2 fits ran with `OMP_NUM_THREADS=2`. No v1 column was renamed in v2 (v1 and v2 originals
equal on every v1 column), so no column had to be filled.

| method | held-out pair acc | unseen LODO | jitter | GIS dropped | vacuum dropped | exam mean (SE) | near / exact ties |
|---|---|---|---|---|---|---|---|
| equal_rank_v1 | 0.856 | | 0.997 | 0.144 | 0.055 | 0.399 (0.016) | 0.29 / 0.00 |
| equal_rank_v2 | 0.863 | | 0.997 | 0.146 | 0.058 | 0.400 (0.015) | 0.29 / 0.00 |
| **d2_v1** | 0.977 | 0.793 | 0.934 | 0.833 | 0.017 | **0.594 (0.027)** | 0.53 / 0.41 |
| d2_v2 | 0.976 | 0.798 | 0.953 | 0.557 | 0.049 | 0.520 (0.055) | 0.53 / 0.33 |
| d3_v1 | 0.977 | 0.785 | 0.937 | 0.751 | 0.009 | 0.566 (0.023) | 0.45 / 0.33 |
| d3_v2 | 0.977 | 0.795 | 0.958 | 0.510 | 0.154 | 0.541 (0.052) | 0.49 / 0.13 |

- Rule: equal_rank_v2 beats equal_rank_v1 (+0.0015, SE 0.0006); d2_v1 beats equal_rank_v2 (+0.194, SE 0.020); then
  nothing beats d2_v1 (d2_v2 -0.075, SE 0.053; d3_v1 -0.029, SE 0.016; d3_v2 -0.054, SE 0.047). Choice: d2_v1.
- `class_dropped_vacuum` is a blind spot of every method (pair accuracy 0.01-0.15): with the vacuum windows folded
  into background the label looks cleaner to our features (median change in IQR, + = better: `dark_lamella_share`
  +0.81, `looks_vac_as_lam_share` +0.80, `looks_vac_as_gis_share` +0.59, `looks_gis_as_vac_share` +0.46). Nothing
  penalises a missing class. Worth a feature (class present in the image but absent from the label) after the key.
- `class_dropped_gis` separates the variants: v1 combiners 0.75-0.83, v2 0.51-0.56, equal ranks 0.15. The v2 drop is
  uneven over folds (d2_v2 0.17-0.98), so v2's new features or the blur-tell change cost something here; not chased.
- Depth 3 against depth 2: no gain on either copies version; d3 has fewer exact ties (0.41 to 0.33 on v1).
- Same top-1 with d2_v1: d3_v1 154/169, d2_v2 142/169, d3_v2 128/169, equal ranks 124-126/169.
- Fit command at 2 threads: d2_v2 11 min, d3_v2 5 min (other sessions running).

## Cryo-ET exam results (2026-12-17; v2 and exam tables from T031; no GT)
Exam damages: `boundary_jitter`, `class_dropped`, `filled_ring` (752 copies each), 47 groups in 5 folds fixed by
group name. v2 adds `fit_fail_share`, `missed_ring_mass`, `oversized_share`; no v1 column was renamed, and the v1, v2
and exam originals are equal on every shared column. v2 fits ran with `OMP_NUM_THREADS=6` (T031 finished).

| method | held-out pair acc | unseen LODO | jitter | class dropped | filled ring | exam mean (SE) | near / exact ties |
|---|---|---|---|---|---|---|---|
| equal_rank_v1 | 0.660 | | 0.900 | 0.807 | 0.796 | 0.834 (0.008) | 0.32 / 0.00 |
| equal_rank_v2 | 0.743 | | 0.957 | 0.882 | 0.913 | 0.917 (0.010) | 0.38 / 0.00 |
| d2_v1 | 0.957 | 0.771 | 0.981 | 0.709 | 0.977 | 0.889 (0.012) | 0.81 / 0.66 |
| **d2_v2** | 0.960 | 0.825 | 0.994 | 0.953 | 0.980 | **0.976 (0.007)** | 0.40 / 0.11 |
| d3_v1 | 0.964 | 0.793 | 0.987 | 0.818 | 0.976 | 0.927 (0.007) | 0.72 / 0.38 |
| d3_v2 | 0.968 | 0.852 | 0.992 | 0.956 | 0.984 | 0.977 (0.006) | 0.38 / 0.09 |

- Rule: equal_rank_v2 beats equal_rank_v1 (+0.083, SE 0.007); d2_v1 does not beat equal_rank_v2 (-0.029, SE 0.013);
  d2_v2 does (+0.058, SE 0.011); then d3_v1 (-0.049, SE 0.006) and d3_v2 (+0.002, SE 0.002) do not beat d2_v2.
  Choice: d2_v2.
- The gain of v2 is mostly `class_dropped` (0.71 to 0.95 at depth 2): the new `missed_ring_mass` (rings in the image
  with no object) is built for removed vesicles, and `class_dropped` removes all objects in a region. That exam damage
  is close to the training damage `remove_vesicle`, so it tests v2's features less independently than the others.
- v2 also fixes the exact ties (0.66 to 0.11 of tomograms at depth 2) and lifts the unseen damages T019/T027 worried
  about: `remove_vesicle` 0.42 to 0.60, `other_volume` 0.81 to 0.96 (`merge_vesicles` 0.52 to 0.68, not like for like).
- Size: `fit_fail_share` (follows prediction size, rho -0.83 within a tomogram) enters the top 5 importances of both
  v2 models, at 0.028 and 0.024, behind `thickness`, `frag_voxel_share`, `precision` and `missed_ring_mass`. Not at the
  top; to watch in the GT run.
- Depth 3 again gives nothing over depth 2 on the same copies (+0.002, SE 0.002).
- Same top-1 as today's cryo-ET combiner (d2_v1): d2_v2 only 22/47, d3_v2 21/47. The choice changes most picks.

## FIB-SEM key check (run once, 2026-12-17, after d2_v1 was committed as the choice; nothing changed after it)
`scripts/fibsem_key_check.py` (tested first on a random key: every method 25-29%). Pick = rank-1 slot of each method;
the d2_v1 picks were checked equal to the frozen backup's `combiner/fibsem/fibsem_picks.csv`. Spread: 95% bootstrap
over the 74 look-alike groups (36 groups plus single images). Outputs in `$RESULTS_DIR/max/combiner/key_check/`.

| method | correct / 169 | accuracy | 95% over groups | mean over groups | groups with no right pick | wrong picks to model_1 / 2 / 3 |
|---|---|---|---|---|---|---|
| **d2_v1 (chosen)** | 48 | 28.4% | 19.7-37.9% | 24.3% | 61% | 78 / 9 / 34 |
| d2_v2 | 44 | 26.0% | 17.6-35.3% | 26.1% | 61% | 72 / 15 / 38 |
| d3_v1 | 51 | 30.2% | 20.5-40.5% | 25.7% | 64% | 75 / 11 / 32 |
| d3_v2 | 38 | 22.5% | 15.1-30.6% | 25.1% | 64% | 75 / 14 / 42 |
| equal_rank_v1 | 57 | 33.7% | 23.5-44.7% | 30.9% | 57% | 78 / 4 / 30 |
| equal_rank_v2 | 56 | 33.1% | 23.0-44.0% | 30.3% | 58% | 80 / 4 / 29 |

References: chance 25%; consensus 28-36%; sam's random forest 82% (trained on the key, so not comparable).

- The chosen combiner does not beat chance by more than the spread over groups: 28.4%, interval 19.7-37.9%. No
  variant does. What the copies measure (held-out pair accuracy 0.98) does not carry over to telling the proofread
  label from the model labels.
- Most wrong picks go to `model_1` (78 of 121 for d2_v1): the proofread label and `model_1` take 126 of the 169 picks
  (75%). Our features separate the good labels from the poor ones but not the proofread one from the best model.
- Equal ranks do better than every combiner (33-34%), within the same spread. The selection rule chose against them
  on the exam damages; the key is not used to revisit that choice.
- Where d2_v1 and equal_rank_v1 differ (43 images), equal ranks are right in 21 and d2_v1 in 12.
- For the presentation: a proof of concept that does not solve the FIB-SEM pick, reported as it came out.

## 3D GT check (run once, 2026-12-17, after the cryo-ET choice d2_v2 was committed in 2e13eac; nothing changed after it)
`scripts/evaluate.py --scores combiner/gt_check/t033_scores_3d.parquet` (every variant, plus `geomean` from the
backup as the previous default; all 376 cryo-ET and 200 placenta predictions). GT volumes: cryo-ET 008, 020, 024, 030,
042; placenta WL011, WL019. Per-volume table: `combiner/gt_check/eval_t033_scores_3d.csv`, log `evaluate_run.log`.

| dataset | yardstick | method | mean rho | min rho | top-1 |
|---|---|---|---|---|---|
| cryo-ET | Dice | **d2_v2 (chosen)** | 0.41 | 0.19 | 2/5 |
| cryo-ET | Dice | d2_v1 (backup combiner) | 0.32 | 0.05 | 0/5 |
| cryo-ET | Dice | d3_v2 | 0.48 | 0.19 | 2/5 |
| cryo-ET | Dice | equal_rank_v2 | 0.47 | 0.26 | 0/5 |
| cryo-ET | Dice | geomean (T010, not a candidate) | 0.67 | 0.48 | 1/5 |
| cryo-ET | object F1 | **d2_v2 (chosen)** | 0.43 | -0.14 | 0/5 |
| cryo-ET | object F1 | d2_v1 | 0.41 | 0.14 | 1/5 |
| cryo-ET | object F1 | d3_v1 / d3_v2 | 0.54 / 0.53 | 0.31 / 0.36 | 0/5 |
| cryo-ET | object F1 | geomean | 0.44 | -0.07 | 1/5 |
| placenta | Dice | **equal_rank_v2 (chosen)** | -0.12 | -0.12 | 0/2 |
| placenta | Dice | d2_v1 / geomean | -0.05 / -0.05 | -0.56 / -0.59 | 0/2 / 1/2 |
| placenta | background Dice | **equal_rank_v2 (chosen)** | 0.32 | 0.26 | 0/2 |
| placenta | background Dice | d2_v1 / geomean | 0.40 / 0.38 | 0.04 / 0.01 | 0/2 / 1/2 |

- Cryo-ET: the v2 copies help against the backup combiner (Dice rho 0.32 to 0.41, top-1 0/5 to 2/5), as the exam
  damages said. But the T010 geometric mean, which no copies-trained method was compared against in the rule, ranks
  best by Dice (0.67, lowest volume 0.48). By object F1 the depth-3 models rank best (0.53-0.54), the opposite of the
  exam damages, where depth 3 gave nothing. Five volumes of 8-10 predictions: differences of 0.1 in mean rho are
  within what one volume can swing.
- Placenta: with two GT volumes nothing is separated. No method ranks tissue Dice right (all means <= 0); by
  background Dice the chosen equal_rank_v2 is the steadiest (0.26 and 0.38) but not the best on average.
- Nothing is changed after this run: the choices stay cryo-ET d2_v2, placenta equal_rank_v2, FIB-SEM d2_v1. What the
  GT run shows is reported as it came out, including that the earlier geomean default does better on cryo-ET Dice.

## Deliverables
Redone on main 5512d91 (T031, T035, T037 merged), which rewrote `scripts/deliverables.py`:
- Methods: cryo-ET `combiner_v2` (default = d2_v2), `geomean`, `combiner`; placenta `equal_rank_v2` (default),
  `geomean`, `combiner`; FIB-SEM `combiner` (= d2_v1), `equal_rank`, unchanged. The default drives the review order
  and the 3D maps; the review compares it with the second method (`METHODS[:2]`, in place of
  `review.REVIEW_METHODS`, which is left as it is).
- v2 methods are frozen from `combiner/<dataset>_d2_v2/` into `models/<dataset>/<method>/`; `combiner_v2` breaks its
  exact ties with the v2 equal ranks, as `combine_scores.py` does.
- T031's `make_copies.py` now writes placenta `ctx_frag_share` instead of `frag_share`, so the v1 placenta combiner
  would have scored that feature as NaN: the v1 models read `frag_share = -ctx_frag_share`
  (`combine_scores.with_v1_columns`). Any model column still missing stops the run; a cached feature table that
  lacks a column a frozen model reads is recomputed.
- Checked in a scratch folder (2 placenta ROIs, 2 cryo-ET tomograms, no 3D maps): `equal_rank_v2` and `combiner_v2`
  equal `combine_scores.py`'s scores to the last digit; geomean and combiner equal the backup's. All 40 tests pass.
  `submission/` itself has not been rerun.

## Notes
- Depth 2 on v1 copies is the backup (T025). Depth 3 on v1 can start now; v2 waits for T031.
- More depth means more capacity to learn our damage functions: watch the gap between seen and unseen damages.
- `combine.py` keeps its interface (sam uses it in T010); only `combine_scores.py` gets the new option.
