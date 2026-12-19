---
id: T015
title: "Training copies: label damages and image variations, features per copy, all datasets, without the GT"
owner: max
status: done
branch: max/T015-training-copies
depends: [T007, T011]
---

## Goal
Make the copies the combiner (T013) learns from, and the table "which feature reacts to which change". Everything
starts from the predictions we have, never from the ground truth (GT). Old id C3, rewritten.

Design: `notes/max_combining_draft.md` (snapshot; the T013 worktree holds the copy that is kept up to date). Read the
sections "Copies the combiner learns from" and "The table T015 writes and T013 reads".

## Done when
- `src/hack/common/damage.py`: one interface, `damage(label, kind, level, rng)` for label damages and misregistration,
  and `vary_image(image, kind, level, rng)` for image nuisances. It wraps `src/hack/features/fibsem_damage.py` (2D,
  several classes) and the damages in `scripts/placenta_damage_test.py` (3D, binary). Shared file: announce to sam.
- `scripts/make_copies.py --dataset {fibsem,cryoet,placenta}` writes `$RESULTS_DIR/max/training/<dataset>_copies.parquet`
  in the layout of the draft (copy kinds `original`, `image_nuisance`, `label_damage`, `misregistration`,
  `wrong_image`, with `target`, `group`, `ctx_` columns). It can resume, and it runs in parallel (joblib).
- Time per copy measured first, then the number of copies per prediction chosen to fit in about an hour per dataset.
  Mostly mild damages: real model errors are mild.
- Table and figure: median relative change of each feature per copy kind and damage. A feature that moves under
  `image_nuisance` is unstable; one that does not move under `label_damage` is blind to it.

## Notes
- Order: placenta and cryo-ET first (feature code on main: `cryoet_wall`, `placenta_image`), then FIB-SEM: T011 pushed
  `hack.features.fibsem_features.features(image, label, pixel_nm) -> dict` and it is already in this branch (be6b82a).
- FIB-SEM `group`: the lamella look-alike groups (36, see notes/sam.md). If no code gives them yet, compute them here
  and say how. `wrong_image` must take its label from another group, never a repeat exposure of the same lamella.
- 3D volumes are 537 MB: one at a time (`hack.common.io.read_tiff` memory-maps). Recompute image-side intermediates
  (cryo-ET candidates, placenta texture and gradient) for `image_nuisance` copies only.
- Never read `key.csv` or GT here.

## Results (max, 2026-12-16 evening)
Code: `src/hack/common/damage.py` (`damage`, `misregister`, `vary_image`, `KINDS` with mild/strong levels, 3 mild in 4),
`src/hack/features/fibsem_groups.py` (look-alike groups, thumbnail correlation > 0.95 as in notebook 01: 36 groups
holding 131 images, 38 singletons; cached in `results/max/fibsem/groups.csv`), `scripts/make_copies.py` (one shard per
volume or image, resume, refuses to mix counts), `scripts/copy_reactions.py` (table and figure).
`scripts/placenta_damage_test.py` now imports `damage` from common; its output is identical to before the move.

Layout notes for T013: `pred_id` is a str everywhere. `wrong_image` rows have `pred_id = "<source volume>/<source
pred>"` and no original of their own: compare them with the originals of their volume. 3D byte-identical duplicates
get no copies, only an original row copied from the first file of their group. A damage that cannot be placed (no
crack to delete) gives no row. The rule for "reacts": a median move of at least 0.25 times the feature's IQR across
originals; that threshold was fixed before the first run.

Time per copy, measured with `--time` on one unit: placenta 1.2-1.5 s (preparing a varied image: 3 s), cryo-ET 0.3-0.7 s
(ring search 7-9 s per image, peak 1.2 GB), FIB-SEM 1.3-1.4 s. Another session shared the 12 cores during the placenta
run, so its wall time is longer than the estimate.

| dataset | per prediction | per volume | copies | wall time |
|---|---|---|---|---|
| placenta | 24 label damages, 6 misregistrations | 6 varied images, 20 wrong-image labels | 7656 (200 originals) | 33 min, 6 jobs |
| cryo-ET | 30 label damages, 8 misregistrations | 8 varied images, 30 wrong-image labels | 19082 (376 originals) | 3.7 h, 4 jobs, sharing the cores with FIB-SEM |
| FIB-SEM | 16 label damages, 4 misregistrations | 4 varied images, 12 wrong-image labels | 17159 (676 originals, 74 groups) | 1.7 h, 6 jobs (started by the T013 session) |

Placenta reactions (`results/max/training/placenta_reactions.{csv,png}`):
- No feature moves under the image changes (edge changes by less than 1 % even under strong blur and gamma), so no
  feature is unstable; that may also mean the image changes are too weak to teach the combiner anything.
- `edge` drops under every damage, most under strong dilate/erode (-0.7, -0.9 IQR), shift (-0.7) and wrong image (-0.8).
- The structure counts barely move under anything except speckle, which they catch by -25 to -75 IQR. Speckle that
  large is easy, and maybe not realistic: even mild speckle flips 2 % of the volume.
- `frag_share` *rises* (looks better) under add and dilate, because new tissue joins fragments into larger pieces. A
  monotone constraint in T013 would fight this direction.

Cryo-ET reactions (`results/max/training/cryoet_reactions.{csv,png}`):
- `merge_vesicles` moves no quality feature (all medians about 0). The features that could see a merge, `n_objects`
  and `largest_share`, are context columns. Merged vesicles were the error that Dice hid in T003, so this is a real gap.
- `vesicle_recall` is unstable: it drops under blur (-0.6 IQR mild, -1.6 strong), and `thickness` drops under strong
  blur (-0.9). Both read the image's rings, which blur weakens.
- `precision` *rises* under erode and misregistration (+1.7 IQR at a strong shift). The wall profile is fitted to the
  label itself, so a label that slides off the wall still finds "its" wall. `thickness` and `completeness` catch those
  damages (-3 to -9 IQR).
- `wrong_image` is caught by `vesicle_recall` (-7 IQR) and mildly by `precision` and `thickness` (-0.5).
- Speckle is caught by the structure counts by tens of IQR, as on placenta.

FIB-SEM reactions (`results/max/training/fibsem_reactions.{csv,png}`):
- Unstable under the image changes: `looks_gis_as_vac_share`, `sep_gis_vac`, `edge_lam_vac_ratio`,
  `edge_gis_vac_ratio`, `edge_bg_vac_ratio`.
- Blind to every label damage and misregistration: `crack_below_gis_per_width`, `looks_crack_as_lam_share`,
  `sep_lam_vac`, `sep_lam_gis`, `c1_n_tiny`, `c1_n_holes`, `c1_hole_voxel_share`, `c2_n_tiny`, `c4_n_tiny`.
- Features that drop by 0.25 IQR or more: 21-30 under speckle, 13-24 under misregistration, 18 under wrong image,
  only 1-8 under each boundary or blob damage, and 0-1 under `cracks_deleted`. 8 features *rise* under some damage.
- The copies lack the 7 image context columns that main added later (46a16e0: `ctx_snr`, `ctx_sharp`, `ctx_drift`,
  `ctx_dark`, `ctx_bright`, `ctx_split`, `ctx_saturated`). The quality features are unchanged. Not re-run, by
  decision of T013 (already fitted, the columns go unused; they could make the blur tell worse): review at the 09:00
  sync. A re-run gives the same copies, since the seeds are fixed per image.
