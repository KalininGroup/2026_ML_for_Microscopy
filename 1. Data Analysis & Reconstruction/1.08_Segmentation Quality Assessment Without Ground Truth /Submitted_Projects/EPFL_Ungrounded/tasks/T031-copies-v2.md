---
id: T031
title: "Copies v2: new features, placenta frag_share as context, no blur tell, exam damages (stress test)"
owner: max
status: done
branch: max/T031-copies-v2
depends: [T015, T027, T029]
---

## Goal
Regenerate the training copies (T015) with what T013 showed was missing, and add a stress test of "exam" damages that
are never used in training. A damage put in training is learned as that damage, and depth 3 (T033) makes this more
likely, so only damages the model never saw can tell whether it learned quality.

## Done when
- `scripts/make_copies.py`:
  - new features from T027 (cryo-ET) and T029 (FIB-SEM) in the adapters' `features()`;
  - `STRUCT_CTX` per dataset: placenta `frag_share` becomes context (it rises when a mask grows, T013 review);
  - the 7 FIB-SEM image context columns (`ctx_snr` ... `ctx_saturated`) present (they come from the current code);
  - part of the damaged copies also get an image nuisance, so a blurred image no longer means "original" (the blur
    tell: blurred copies scored 0.23 above their originals).
- `src/hack/common/damage.py`: `EXAM_KINDS[dataset]`, used only by a separate `--exam` run that writes
  `$RESULTS_DIR/max/training/<dataset>_exam.parquet` (same layout, `copy_kind = exam`). Planned exam damages:
  - `class_dropped` (lead): FIB-SEM one whole class merged into its neighbour (all cracks to lamella, the GIS to
    lamella, vacuum windows to background); 3D all objects in a region removed;
  - boundary jitter (a rough, noisy boundary with the same area);
  - cryo-ET filled ring (a vesicle labelled as a solid disk);
  The list is written here before any fit, and not changed after seeing a result.
- Tables rebuilt for all three datasets, and `scripts/copy_reactions.py` rerun. It shows the new features react to
  `merge_vesicles`, `remove_vesicle` and `cracks_deleted`.

## Before starting (added 2026-12-17, after T027 and T029 were merged)
All dependencies are in main: T027 (PR #12) and T029 (PR #13). This worktree is at 0e2622c, so all three datasets can
run, not only placenta.

Features to put in the copies:
- Cryo-ET (T027, `src/hack/features/cryoet_objects.py`): `oversized_share`, `fit_fail_share`, `missed_ring_mass`.
  Leave out `missed_ring_strength`: it fails the damage test (71%) and has rho 0.95 with the mass.
- FIB-SEM (T029): `unlabelled_crack_share` and `labelled_crack_support`. `features()` computes the crack candidates
  itself, so they appear without changing the adapter.

Rebuild the cryo-ET copies. T027 fixed `merge_vesicles` in `common/damage.py` (commit 4b4530d): it now joins only
nearby vesicles that share a slice, and the merge happens in 332 of 336 copies instead of 313. The v1 cryo-ET copies
were made with the old merge; keep them for T033's comparison, but say in the comparison that the merge differs.

Overlaps found by a check of T027 against T019 (376 cryo-ET predictions, Spearman within each tomogram, no ground
truth used; T027 features are higher-is-better, T019 shares higher-is-worse, so a negative rho means agreement):
- `fit_fail_share` is mostly T019's `wrong_share` again (rho -0.78). The 1,116 objects T019 calls wrong for a failed
  fit come from the same ring fit. Do not put both in the copies. T019's single `evaluate.py` run found `wrong_share`
  nearly unrelated to quality (rho 0.06 with Dice), so expect little from `fit_fail_share` too.
- `oversized_share` (-0.73) and `fit_fail_share` (-0.83) follow prediction size within a tomogram. Rule 3 says a
  feature must not be just a size measure: keep size as context next to them, and check in `copy_reactions.py` that
  they react to `merge_vesicles` beyond what size explains.
- `missed_ring_mass` orders predictions like `vesicle_recall` inside each tomogram (median rho 1.00, only 3 pairs out
  of order over 46 tomograms). It adds nothing to the per-tomogram ranking, only to scores compared across tomograms.
  It reads the same ring candidates that T015 found unstable under blur: check the mass under blur as well.

Threads: T033, T035 and T037 run at the same time. Keep this task to 12 jobs, not the 16 planned below for FIB-SEM,
so max's runs stay near 24 threads in total.

## Notes
- Placenta needs neither T027 nor T029: run it first.
- This PC has 40 threads and sam shares it: at most 24 for max's runs in total. Expected times: placenta about 15 min
  (12 jobs), FIB-SEM about 40 min (16 jobs), cryo-ET about 1.5 h (12 jobs).
- A resume must use the same counts (shard `config.json`); new features mean new shards, so write v2 shards to
  `training/<dataset>_shards_v2/` and keep v1 tables for T033's comparison.
- `damage.py` is in common/: tell sam before changing it.

## Decisions (2026-12-17, before any fit on v2 or exam copies)
- **Matched image mix (blur tell).** Each unit has its original image and `n_image` varied images. Every prediction
  is scored on every version (target 1). Each damaged, misregistered or wrong-image copy is scored on a version drawn
  uniformly from the same list, so good and bad copies see the same mix of image changes. About n/(n+1) of the
  damaged copies are on a varied image. New id columns `image_id` (`o`, `i0`, ...) and `image_change`, also added to
  `combine.ID_COLUMNS`. Each copy has its own seed.
- **Exam damages** (`damage.EXAM_KINDS`, written before any fit, not to be changed after a result):
  - placenta: `class_dropped` (0.10, 0.25 of the in-plane area, a box over all z around a labelled voxel),
    `boundary_jitter` (2, 4 voxels);
  - cryo-ET: `class_dropped` (0.10, 0.25), `boundary_jitter` (1, 2), `filled_ring` (0.3, 1.0 of the vesicles);
  - FIB-SEM: `class_dropped_gis` (GIS to lamella), `class_dropped_vacuum` (vacuum to background),
    `boundary_jitter` (30, 80 nm).
  There is no crack variant of `class_dropped`: all cracks to lamella is `cracks_deleted` at 1.0, which is in
  training. `boundary_jitter` is a smooth random in-plane displacement (sigma 2 px). In 3D it keeps the voxel count
  exactly; on FIB-SEM it is a nearest-neighbour warp.
- Counts as in T015, so v1 and v2 compare one to one (labels / misregistrations / varied images / wrong-image
  labels): placenta 24/6/6/20, cryo-ET 30/8/8/30, FIB-SEM 16/4/4/12.
- Outputs: `training/<dataset>_copies_v2.parquet` (shards `<dataset>_shards_v2/`) and `<dataset>_exam.parquet`
  (originals plus exam copies, original image only; shards `<dataset>_exam_shards/`). The v1 tables are untouched.
  Reactions are in `<dataset>_<table>_reactions.*`, compared with the same prediction on the same image version. The
  tell is in `<dataset>_tell.csv` (`scripts/copy_tell.py`).
- Check of the tool: `copy_reactions.py --table copies` gives exactly the T015 v1 numbers (max difference 0), and
  `copy_tell.py` on the v1 FIB-SEM copies gives blur +0.229 (T013: 0.23) and the other image changes within 0.01.

## Results (2026-12-17; copies only, no GT, no key)
| dataset | v2 copies | quality / ctx columns | exam table | wall time (12 jobs) |
|---|---|---|---|---|
| placenta | 7656 (200 originals) | 7 / 7 | 984 (784 exam) | 46 min (copies, exam, reactions, tell) |
| FIB-SEM | 17122 (676 originals) | 68 / 37 | 3380 (2704 exam) | 2.25 h |
| cryo-ET | 19082 (376 originals) | 14 / 5 | 2632 (2256 exam) | 4.9 h (about 9 s per copy, against 2.5 s timed alone) |

**Image mix matched** (share of each target's rows per image change; for example, blur: placenta 15.5% of bad rows
and 15.1% of good rows, FIB-SEM 19.9% and 20.0%, cryo-ET 20.1% and 19.6%). Every other change is within 1.1 points.

**Blur tell gone** (`copy_tell.py`, held-out folds by group, default depth-2 combiner):
| dataset | blur gap v1 | blur gap v2 | other changes v2 | held-out pair accuracy v1 -> v2 |
|---|---|---|---|---|
| FIB-SEM | +0.229 | -0.003 | within 0.001 | 0.977 -> 0.976 |
| placenta | -0.001 | -0.002 | within 0.002 | 0.943 -> 0.945 |
| cryo-ET | +0.001 | **-0.071** | within 0.008 | 0.957 -> 0.961 |

**Placenta.** `frag_share` is now context. No feature moves under an image change, as in v1. `edge` drops under
strong dilate (-0.74 IQR). Exam:
- `boundary_jitter` is caught: component counts -3 IQR at the strong level, `edge` -0.41.
- `class_dropped` (a box of 10-25% of the in-plane area emptied) is nearly invisible: `edge` moves -0.02 IQR and the
  counts +0.03. A whole region missed is a blind spot of the placenta features.

**FIB-SEM.**
- The 7 `ctx_` image columns and the two T029 crack features are in.
- `unlabelled_crack_share` drops in 92-94% of `cracks_deleted` copies and 82-89% of `crack_as_vacuum` copies, but
  only by -0.01 to -0.11 IQR at the median. So `copy_reactions` flags it "blind" at its 0.25 IQR threshold, as T029
  saw: a steady move, small next to the spread across images. It is not unstable under blur (+0.03 IQR at the
  strong level).
- `labelled_crack_support` hardly moves under the crack damages: its drop share is 0.37-0.46 under the mild levels
  and NaN under the strong ones, where no labelled crack is left.
- Unstable under image changes: `sep_gis_vac`, `edge_lam_vac_ratio`, `edge_gis_vac_abs_nm`, `edge_gis_vac_ratio`,
  `edge_bg_vac_abs_nm`, `edge_bg_vac_off_share`, `edge_bg_vac_ratio`. v1 listed `looks_gis_as_vac_share`,
  `sep_gis_vac` and three `*_ratio`; the varied images are new draws, so the borderline columns differ.
- Exam:
  - `class_dropped_gis` is caught by a wide margin (`misfit_share` -515 IQR, `lam_over_vac_per_width` -216);
  - `boundary_jitter` is caught (strong: stray features -18 to -38 IQR, edge features -1 to -9). At 54 nm per
    pixel the mild level moves only about 0.1% of the pixels;
  - `class_dropped_vacuum` is a blind spot. No feature drops by more than 0.25 IQR, and `looks_vac_as_lam_share` and
    `dark_lamella_share` even rise by +0.8. With no vacuum left, the vacuum features become NaN instead of getting
    worse.

**Cryo-ET.** The three T027 features are in; all 11280 label damages were placed (T027's merge).
- They react to the damages they were made for (drop share; median move in IQR, mild / strong):
  - `merge_vesicles`: `fit_fail_share` 0.96 / 1.00 (-0.04 / -0.19), `oversized_share` 0.74 / 0.99 (-0.13 / -0.55);
  - `remove_vesicle`: `missed_ring_mass` 0.94 / 0.99 (-1.00 / -2.96).
- Size check (rule 3): a merge leaves the size unchanged (all 1666 copies move less than 0.25 IQR). Among them,
  `fit_fail_share` drops in 97% and `oversized_share` in 80%, so their reaction to a merge is not a size effect. But
  both also drop under `add` (100% and 63%), so they read any label put where no ring is, not only merges.
- **`missed_ring_mass` is unstable under blur** (-0.63 IQR mild, -2.38 strong, flagged), as `vesicle_recall` is
  (-0.67 / -1.99). It uses the same ring candidates, and blur weakens the rings. T027 asked for this check, and it
  fails.
- Because of that, **blurred cryo-ET copies now score 0.071 below their originals** (held out). In v1 the
  combiner had learned "blurred means good", which hid the effect (+0.001). v2 shows the real cost of two
  image-dependent features. Within one tomogram every prediction shares the image, so the per-tomogram ranking is
  not affected; scores compared across tomograms of different sharpness are. Possible next step: an image-only
  sharpness context column for cryo-ET, like FIB-SEM `ctx_sharp`, so the model can condition on it.
- Exam (median IQR, mild / strong):
  - `boundary_jitter` is caught by `precision` (-0.53 / -1.35), `thickness` (-0.72 / -2.32) and `oversized_share`
    (-0.96 / -3.04);
  - `filled_ring` is caught by `precision` (-0.74 / -1.82), `fit_fail_share` (-0.63 / -2.05) and `thickness`
    (-1.47 strong);
  - `class_dropped` (a region emptied) is caught by `missed_ring_mass` (-2.79 / -4.98, drops in 96% of the copies
    whose size hardly moved) and `vesicle_recall` (-2.23 / -4.18).
  No cryo-ET exam damage is invisible.

Not compared here: the v1 cryo-ET copies were made with the old `merge_vesicles` (before T027's fix, 4b4530d), so
a v1-v2 comparison on cryo-ET mixes that change with the others.

Outputs in `$RESULTS_DIR/max/training/`: `<dataset>_copies_v2.parquet`, `<dataset>_exam.parquet`,
`<dataset>_{copies_v2,exam}_reactions{.csv,_drop.csv,.png}`, `<dataset>_tell.csv`, `<dataset>_v2_run.log`
(`<dataset>_copies_reactions.*` is the v1 table rerun with the new script, identical to T015's).
