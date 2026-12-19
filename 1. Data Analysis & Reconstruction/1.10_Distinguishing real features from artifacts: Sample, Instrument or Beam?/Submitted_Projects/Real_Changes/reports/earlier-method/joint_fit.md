# Joint fit of the 5 filters: comparison with the per-frame fit (2026-12-17)

Experiment copy only (`1.10/experiments-joint`). The current method (`restore_mode = "per_frame"`) is unchanged and
still the default. Nothing here is a decision; the numbers are for Anders to judge.

## What was tried

`[filters] restore_mode = "joint"` (src/origin/restore.py, `restore_joint`). All 5 filters are fitted at once so that
the corrected frames y_k = X_k w_k are as alike as possible:

    minimise  sum over the 10 pairs |y_i - y_j|^2   (means removed)
    subject to sum_k |y_k|^2 fixed (one global contrast constraint, "option 1")

Because sum over pairs |y_i - y_j|^2 = n sum_k |y_k|^2 - |sum_k y_k|^2, with the total contrast fixed this is the same
as making |sum_k y_k|^2 largest: the generalized eigenvector with the LARGEST eigenvalue of C w = lambda D w, where
C = all blocks X_i^T X_j (605 x 605) and D = its diagonal blocks X_k^T X_k plus the ridge of `_fit`
(noise * n_pixels + ridge * trace/size on each block's diagonal). Equivalently the smallest eigenvalue of the
"disagreement" matrix n D - C against D (multi-set CCA, MAXVAR). Solved with scipy.linalg.eigh(C, D), top vector only.

- Sign: one global sign (sum of the 5 centre weights made positive). It does not change any similarity.
- Size: one global factor so that the mean variance of the corrected frames equals the mean variance of the recorded
  (centre-column) frames; then noise left = noise * sum w^2 per frame, as `compare` expects.
- Smear restoration: the same joint fit per angle (5 x 11 weights), best angle chosen as before (smallest sum).
  The per-frame smear fit uses unit gain (weights sum to 1); the joint fit has the contrast constraint instead, so
  unit gain is NOT applied in joint mode (both constraints at once would be over-determined).
- `restore_reference` and `restore_rounds` are ignored in joint mode (there is no reference and no rounds).

### Constraint check: does a frame collapse?

The single global constraint was kept. Over all 810 recordings (free restoration), corrected/recorded variance per
frame: minimum 0.09 (practice-14-025), 1st percentile 0.38, median of each recording's minimum 0.92. So no frame goes
to zero in absolute terms. Relative to the other frames of the same recording, 7 of 810 recordings have a frame below
0.1 of the recording's mean ratio (lowest 0.012, practice-23-025); all 7 are instrument recordings, where other frames
are amplified rather than this one collapsing. 1.7% of recordings have a frame below 0.3. A per-frame constraint
(each |y_k|^2 fixed: the SUMCOR problem, needs an iterative solver) was not tried.

### What the joint filters look like (important for reading the numbers)

The joint filters are NOT "the frame, lightly corrected". The top eigenvector keeps the single most shared component
of the 5 frames and drops the rest: for case-003 (sample) the filter is a low-pass (|H| = 1.37 below 0.05 cycles/px,
0.07 at 0.15-0.2, centre weight 0.017); for case-025 (beam) a band-pass peaking near 0.1-0.15 cycles/px (centre weight
about 0). With two identical frames the solution is the strongest-variance band of the frame, not the identity
(without the ridge it would be undetermined). Because the parts where frames disagree are filtered out, all
similarities rise (see the grids): the step in case-011 drops from about 0.95 vs 0.52 to 0.97 vs 0.89 in the free
list (it is still clear in the smear list), and beam fading in case-025 is flatter.

## Results

Same folds (config/cv/folds.json), same start config (config/config-start.toml), 5 models re-tuned on the joint
evidence into config/cv-joint/. Numbers from scripts/reproduce.py `score_table` / `sure_table`. "Sure-correct" =
correct among answers reported as sure / number reported as sure.

| | per-frame (config/cv) | joint (config/cv-joint) |
| --- | --- | --- |
| test (30, out of fold): correct | 28/30 | 27/30 |
| test: macro-F1 | 93.3 | 90.0 |
| test: challenge score | 88.8 | 82.3 |
| test: sure-correct | 21/21 | 18/21 |
| synthetic validation (120, majority vote): correct | 113/120 | 111/120 |
| validation: macro-F1 | 94.2 | 92.6 |
| validation: sure-correct | 94/97 | 91/95 |
| tuning, out of fold (600): correct | 565/600 | 567/600 |
| submission (60): sample / instrument / beam | 21 / 19 / 20 | 22 / 18 / 20 |
| submission: not sure | 16 | 16 |
| submission: answers that change | - | 1 (case-089: instrument, not sure -> sample, not sure) |

Labelled test recordings whose answer or sureness changes (per-frame -> joint):

- case-055 (instrument): instrument, not sure -> sample, sure (wrong)
- case-079 (instrument): sample, not sure -> sample, sure (wrong in both, now sure)
- case-085 (sample): beam, not sure -> instrument, sure ("faint focus or astigmatism step"; wrong in both, now sure)
- case-026, case-034, case-050 (beam): beam, sure -> beam, not sure

Validation recordings that change: practice-24-010 (sample) sample not sure -> beam sure (wrong);
practice-24-027 (instrument) instrument not sure -> sample not sure (wrong); practice-21-011, practice-21-021 (beam)
and practice-22-026 (instrument) stay right but become not sure.

Re-tuned thresholds move as expected from the higher similarities: beam_change per model
0.083/0.077/0.077/0.102/0.102 (per-frame) -> 0.044/0.055/0.041/0.059/0.063 (joint); faint_step_gap also lower.

### Timing

Whole measurement (all evidence, not only the restoration), 10 worker processes on arm64 macOS:
90 challenge recordings 5.5 s wall / 50.6 s CPU per-frame vs 6.5 s / 55.7 s joint, i.e. about 0.56 vs 0.62 CPU s per
recording; 720 synthetic recordings with joint 44 s wall / 418 s CPU (0.58 CPU s per recording). The restoration step
alone (free + 12 smear angles) is about 0.5 s per recording in both modes. Re-tuning the 5 models: about 2 min.

### Similarity grids (1 - unexplained; free list, then smear list)


**per-frame case-003 free similarity**

```
       1      2      3      4      5
1  1.000  0.941  0.944  0.948  0.945
2  0.941  1.000  0.940  0.944  0.943
3  0.944  0.940  1.000  0.948  0.945
4  0.948  0.944  0.948  1.000  0.946
5  0.945  0.943  0.945  0.946  1.000
```

**per-frame case-003 smear similarity**

```
       1      2      3      4      5
1  1.000  0.909  0.912  0.921  0.909
2  0.909  1.000  0.907  0.911  0.908
3  0.912  0.907  1.000  0.916  0.910
4  0.921  0.911  0.916  1.000  0.914
5  0.909  0.908  0.910  0.914  1.000
```

**per-frame case-011 free similarity**

```
       1      2      3      4      5
1  1.000  0.947  0.955  0.514  0.531
2  0.947  1.000  0.952  0.506  0.529
3  0.955  0.952  1.000  0.524  0.551
4  0.514  0.506  0.524  1.000  0.931
5  0.531  0.529  0.551  0.931  1.000
```

**per-frame case-011 smear similarity**

```
       1      2      3      4      5
1  1.000  0.906  0.920  0.340  0.372
2  0.906  1.000  0.912  0.346  0.373
3  0.920  0.912  1.000  0.377  0.406
4  0.340  0.346  0.377  1.000  0.887
5  0.372  0.373  0.406  0.887  1.000
```

**per-frame case-025 free similarity**

```
       1      2      3      4      5
1  1.000  0.666  0.498  0.457  0.401
2  0.666  1.000  0.719  0.590  0.485
3  0.498  0.719  1.000  0.744  0.631
4  0.457  0.590  0.744  1.000  0.783
5  0.401  0.485  0.631  0.783  1.000
```

**per-frame case-025 smear similarity**

```
       1      2      3      4      5
1  1.000  0.611  0.319  0.207  0.110
2  0.611  1.000  0.633  0.465  0.307
3  0.319  0.633  1.000  0.677  0.507
4  0.207  0.465  0.677  1.000  0.716
5  0.110  0.307  0.507  0.716  1.000
```

**joint case-003 free similarity**

```
       1      2      3      4      5
1  1.000  0.984  0.986  0.986  0.983
2  0.984  1.000  0.985  0.986  0.983
3  0.986  0.985  1.000  0.988  0.981
4  0.986  0.986  0.988  1.000  0.986
5  0.983  0.983  0.981  0.986  1.000
```

**joint case-003 smear similarity**

```
       1      2      3      4      5
1  1.000  0.956  0.953  0.958  0.952
2  0.956  1.000  0.947  0.949  0.952
3  0.953  0.947  1.000  0.945  0.939
4  0.958  0.949  0.945  1.000  0.953
5  0.952  0.952  0.939  0.953  1.000
```

**joint case-011 free similarity**

```
       1      2      3      4      5
1  1.000  0.964  0.974  0.891  0.892
2  0.964  1.000  0.970  0.887  0.883
3  0.974  0.970  1.000  0.891  0.883
4  0.891  0.887  0.891  1.000  0.957
5  0.892  0.883  0.883  0.957  1.000
```

**joint case-011 smear similarity**

```
       1      2      3      4      5
1  1.000  0.913  0.929  0.473  0.453
2  0.913  1.000  0.919  0.484  0.463
3  0.929  0.919  1.000  0.524  0.498
4  0.473  0.484  0.524  1.000  0.901
5  0.453  0.463  0.498  0.901  1.000
```

**joint case-025 free similarity**

```
       1      2      3      4      5
1  1.000  0.894  0.830  0.783  0.687
2  0.894  1.000  0.889  0.813  0.726
3  0.830  0.889  1.000  0.875  0.821
4  0.783  0.813  0.875  1.000  0.880
5  0.687  0.726  0.821  0.880  1.000
```

**joint case-025 smear similarity**

```
       1      2      3      4      5
1  1.000  0.823  0.688  0.574  0.492
2  0.823  1.000  0.809  0.669  0.584
3  0.688  0.809  1.000  0.762  0.696
4  0.574  0.669  0.762  1.000  0.789
5  0.492  0.584  0.696  0.789  1.000
```

## Files

- src/origin/restore.py: `restore_joint`, `_restore` (switch), `_ridge_diagonal`
- config/config.toml: `[filters] restore_mode = "per_frame"` (default; "joint" for this experiment)
- src/origin/data.py, scripts/measure.py, scripts/cv.py: `ORIGIN_VARIANT=joint` in the environment makes measure use
  joint mode, the loaders read `evidence-joint.json`, and cv write config/cv-joint with the folds of config/cv
- reports/evidence-joint.json (90), reports/practice/evidence-joint.json (720); per-frame files untouched
- config/cv-joint/model-1..5.toml, folds.json (identical to config/cv/folds.json)
- tests/test_origin.py: `test_joint_fit_of_two_identical_frames_agrees` (same filter for both frames, similarity 1,
  contrast kept). It does not assert identity filters, because the joint fit does not give them (see above).
- The comparison scripts used: in $TMPDIR (compare.py, diff.py, varcheck.py), not part of the repository.

Commands: `ORIGIN_VARIANT=joint uv run python -m scripts.measure data/starter-kit/challenges/05-sample-instrument-beam/data reports/evidence-joint.json`,
the same with `data/synthetic reports/practice/evidence-joint.json`, then `ORIGIN_VARIANT=joint uv run python -m scripts.cv`.
ruff (src scripts tests) clean; pytest 11 passed (per-frame headline tests unchanged).
