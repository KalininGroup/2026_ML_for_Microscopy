---
id: T035
title: "3D error maps: where a cryo-ET or placenta prediction is likely wrong"
owner: max
status: done
branch: max/T035-3d-errormaps
depends: [T009, T027]
---

## Goal
One of the four expected outputs with no task until now (notes/max_T013_review.md, task A): for each cryo-ET and
placenta prediction, a map of where it is likely wrong. Same rules as everything else: no GT, no key, no agreement
between predictions.

## Done when
- `scripts/errormaps_3d.py` writes `$RESULTS_DIR/max/errormaps/<volume>_pred_<id>.tif` (CONTRACTS.md: float32, same
  shape as the prediction, 0 = confident), compressed, one volume at a time.
- Each voxel counts the checks that flag it, as `scripts/fibsem_errormaps.py` does (the units differ, so no weights):
  - cryo-ET: label off the dark wall (`precision`), unlabelled wall along fitted circles (`completeness`), oversized or
    failed-fit objects (T027), fragments (`structure.fragment_map`);
  - placenta: boundary stretches with a weak edge (`edge`, locally), fragments and holes.
- Damage test on copies: the maps light up where a copy was damaged (T015/T031 damages say where); share of damaged
  voxels flagged against the share of undamaged voxels flagged.
- A figure for the write-up; T021 lists the maps among the hand-in.

## Rule written first (2026-12-17, before any run; not changed after seeing a result)
Each check gives a bool map; the error map is their count (float32, 0 = confident).

Cryo-ET (6 checks). `m = (light - z) / (light - dark)` is the membrane value of a voxel, with `dark` and `light` from
the tomogram's typical wall (`cryoet_population.reference(z, rings).profile_med`; dark = offsets 9:12, light = 2:5 and
16:19 as in `ring_features`), read from the image only. When the tomogram has fewer than 10 strong rings (no
reference), the prediction's own fitted-ring profile is used instead, as `ring_features` does.
1. `precision`: an object-slice (`object_table`, 40 pixels or more) whose mean `m` over its label voxels is below 0.5
   is flagged, all its voxels.
2. `completeness`: along each fitted circle (`fit_rings`), the wall band (radius +/- `HALF_WALL`) is cut into 8
   sectors; a sector that is dark (mean `m` >= 0.5) and less than 20 % labelled has its unlabelled band voxels
   flagged. Voxels of other objects are left out.
3. `oversized`: every voxel of an object wider than `WIDE` = 44 voxels.
4. `fit_fail`: the voxels of every object-slice where no circle fits.
5. `fragment`: components under 500 voxels, and holes under 500 voxels (a vesicle lumen is a larger hole).
6. `missed_ring`: a strong ring candidate (strength >= `CUTOFF`) that is not `covered` has its ring flagged
   (radius +/- 2, slices z +/- 2).

Placenta (2 checks).
1. `weak_edge`: boundary voxels (in-plane, as `edge_score`) where the local edge ratio is below 1. Local ratio =
   G(edge x grad) / G(edge x shifted), G a Gaussian (sigma 8 in-plane, 2 in z), `shifted` the mean of `grad` moved by
   +/- `SHIFT` = 8 in y and x (the per-voxel form of `edge_score`'s denominator).
2. `fragment`: components under 1000 voxels and holes under 1000 voxels (larger holes are mostly blood spaces).

Damage test. Copies made on the fly from originals (cryo-ET 12 tomograms x 2 predictions, placenta 8 volumes x 2,
seeded): every `KINDS[dataset]["label_damage"]` kind and every misregistration, mild and strong; one image nuisance
per volume (`vary_image`, kinds in turn).
- damaged voxels = original XOR copy; new flags = flagged in the copy and not in the original, dilated by 2 voxels
  (cryo-ET) or 3 (placenta);
- domain = voxels within 10 (cryo-ET) or 16 (placenta) voxels of either mask;
- enrichment = P(new flag | damaged) / P(new flag | undamaged, in domain).
- **Pass**: enrichment >= 2 for a damage kind at a strength (pooled over its copies). Image nuisances pass when they
  add new flags to under 1 % of the domain.

Implementation note, added after the first map run (81 s per full placenta map) and before any damage-test result:
placenta copies use the 96 central slices of the volume (all 512 x 512 in-plane), for time. Every check reads at most a
few slices along z, and the original and the copy are cropped alike. Thresholds and pass rule unchanged.

## Map run (2026-12-17, after the damage test; the maps are not changed after this)
`scripts/errormaps_3d.py --dataset all --jobs 10`, 54 min in all: 376 cryo-ET maps (47 tomograms, 419 s) and 200
placenta maps (20 volumes, 2822 s, about 80 s a map). Maps in `$RESULTS_DIR/max/errormaps/`, region lists and per-map
counts in `$RESULTS_DIR/max/errormaps_3d/` (`<dataset>_regions.parquet/.csv`, `<dataset>_summary.parquet`).

Flagged voxels per label voxel, summed over all predictions:
- cryo-ET (90329 regions of at least 20 voxels): precision 0.076, completeness 0.060, oversized 0.142, fit_fail 0.207,
  fragment 0.016, missed_ring 0.018. fit_fail and oversized are large because a merged object is flagged whole.
- placenta (234369 regions of at least 50 voxels): weak_edge 0.027, fragment 0.002. A weak_edge region can be very
  large (up to 7.1 M voxels) because the boundary of a placenta label is one connected surface; T037 should read
  `voxels` with that in mind.

Notebook `notebooks/max/11_errormaps_3d` shows two example maps and the damage test; the figure for the write-up is
`$RESULTS_DIR/max/errormaps_3d/figure.png`. `scripts/deliverables.py` now writes the T035 map of each ROI's top-ranked
prediction to `3_quality/maps/<dataset>/`, with the `check` of each region.

## Damage test result (2026-12-17, full sample, 4864 s with 10 jobs)
`scripts/errormaps_3d_damage_test.py --dataset all --jobs 10`; output `results/max/errormaps_3d/damage_summary.csv`.
caught = P(new flag | damaged), false = P(new flag | undamaged, in domain), enr = caught / false. Copies: 24 per
cryo-ET kind and strength, 16 per placenta kind and strength.

| kind | cryo-ET mild (caught / false / enr) | cryo-ET strong | placenta mild | placenta strong |
|---|---|---|---|---|
| miss | 0.35 / 0.015 / 23.7 | 0.37 / 0.037 / 10.3 | 0.36 / 0.088 / 4.1 | 0.32 / 0.140 / 2.3 |
| add | 1.00 / 0.044 / 22.9 | 1.00 / 0.107 / 9.3 | 0.46 / 0.099 / 4.7 | 0.36 / 0.146 / 2.5 |
| erode | 0.10 / 0.026 / 3.9 | 0.27 / 0.030 / 9.2 | 0.46 / 0.083 / 5.6 | 0.49 / 0.093 / 5.3 |
| dilate | 0.55 / 0.138 / 4.0 | 0.91 / 0.230 / 3.9 | 0.44 / 0.069 / 6.4 | 0.45 / 0.071 / 6.3 |
| speckle | 0.97 / 0.020 / 49.2 | 0.97 / 0.058 / 16.9 | 0.90 / 0.424 / 2.1 | **0.87 / 0.771 / 1.13 FAIL** |
| remove_vesicle | 0.32 / 0.003 / 118 | 0.30 / 0.007 / 40.6 | - | - |
| merge_vesicles | 0.97 / 0.004 / 220 | 0.93 / 0.015 / 61.7 | - | - |
| shift | 0.30 / 0.073 / 4.2 | 0.70 / 0.139 / 5.0 | 0.53 / 0.087 / 6.1 | 0.36 / 0.105 / 3.4 |
| rotate | 0.53 / 0.101 / 5.2 | 0.62 / 0.134 / 4.6 | 0.52 / 0.085 / 6.1 | 0.39 / 0.104 / 3.7 |

Image nuisances (noise, blur, gamma, drift; mild and strong): new flags on at most 0.16 % of the domain (cryo-ET, blur
strong) and 0.2 % (placenta). All pass.

**One failure, reported as it is: placenta speckle strong, enrichment 1.13 < 2.** The damage is caught (87 %), but
undamaged voxels near the mask are newly flagged almost as often (77 %). Strong speckle scatters so many small
components over the domain that, once dilated by the 3-voxel tolerance, the fragment and weak_edge flags cover most of
it: the map says "this region is wrong" but cannot say which voxels. The prediction-level signal is still there (a
heavily speckled placenta map is mostly flagged); only the voxel-level localisation fails. The same kind passes at mild
strength (2.1, just above the line) and the rule is not changed after the fact.

Which check does the work (share of damaged voxels caught by each check, from the same csv):
- cryo-ET miss and erode: completeness; add and speckle: fragment (plus precision and fit_fail for add); dilate and
  merge: fit_fail, oversized, precision; remove_vesicle: missed_ring only; shift and rotate: precision.
- placenta: weak_edge for every kind; fragment adds to speckle (0.84 / 0.77), add and miss at mild strength.

## Notes
- Volumes are 537 MB (placenta): `hack.common.io.read_tiff` memory-maps; never load two at once.
- The cryo-ET wall is clear only in averages (T006, T008): a per-voxel flag is noisier than a per-prediction score, so
  smooth or count per object.
