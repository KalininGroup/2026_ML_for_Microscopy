---
id: T019
title: "Exploratory: learn what a vesicle looks like from its own tomogram"
owner: max
status: done
branch: max/T019-exploratory
depends: [T008]
---

## Goal
Use the population of objects in one tomogram (25 to 214 vesicles) to learn what a vesicle looks like there, and
flag the objects unlike the others. Review flags split into "wrong" and "hard to see". Old id C11.

## Done when
- Per object, a distance to the tomogram's typical vesicle; per prediction, the share of atypical objects.
- Evaluated like any other feature with `evaluate.py`.

## Notes
- Was `depends: [T025]`: a priority guard (backup submission first), not a technical need. Changed to [T008]
  on 2026-12-17: it reuses the ring fits and the image ring search of `cryoet_wall`.
- Anchor (decided 2026-12-17): the typical vesicle comes from the strong dark rings of the image itself (no label),
  plus the prediction's own objects for label style. Descriptor: hand-built profiles, robust median/MAD distances.
- Same rules: one tomogram's own objects only, never the other predictions; no GT in any choice.

## Results (2026-12-17)
Code: `src/hack/features/cryoet_population.py`, `scripts/cryoet_population.py` (47 tomograms, ~3 min on 12 cores),
`scripts/cryoet_population_damage_test.py`, notebook `notebooks/max/08_vesicle_population`. Outputs in
`$RESULTS_DIR/max/population/` (`objects.parquet`, `references.parquet`, `population_features.parquet`, `damage_test.parquet`).
- Image anchor: 46 of 47 tomograms have 10+ strong rings (CryoET046 has 9: NaN). The typical wall is the same dark
  dip at the ring radius everywhere; the image cut varies 1.2-2.5 with the noise.
- Objects: 27604 in 376 predictions; 21126 typical, 3752 wrong, 2340 hard to see, 386 unknown (CryoET046).
  By eye the classes read right; one real large vesicle is flagged on `radius` at the cut.
- Changed from the plan: `d_label` is the largest robust z-score of its parts with a fixed cut of 3 (a cut learned on
  the prediction's own objects would absorb errors shared by every object, e.g. a shift); `d_image` searches +/-4 voxels
  and +/-2 of radius around the label's circle, which is what separates "off a clear wall" from "no clear wall".
- Damage test (rule fixed before: strong level, `atypical_share` rises in >= 80 %, 82 copies each): pass `add` 1.00,
  `shift` 0.94, `dilate` 0.91; fail `merge_vesicles` 0.67 (1-4 merges among ~70 objects barely move a share),
  `speckle` 0.52 (specks are under 500 voxels, never objects), `erode` 0.05 (pieces drop under 500 voxels, the
  share falls). `miss`/`remove_vesicle` not caught, as expected.
- Size check (within tomograms without GT, median rho): `atypical_share` vs size 0.81, vs `vesicle_recall` 0.63, vs
  `precision` -0.83. A prediction that labels more faint vesicles collects more odd objects.
- Last check, `evaluate.py` once: `wrong_share` mean rho 0.06 (Dice), 0.21 (obj F1), top-1 1/5 and 0/5;
  `atypical_share` -0.06 / 0.11; `hard_share` -0.02 / 0.01. Nothing tuned after it.
- Decision: no-go as a score term (not in T031 copies or T033). Go as a review list: `objects.parquet` (wrong first,
  with the reason, then hard to see) for T037 level 2 and the 3D error maps of T035.
