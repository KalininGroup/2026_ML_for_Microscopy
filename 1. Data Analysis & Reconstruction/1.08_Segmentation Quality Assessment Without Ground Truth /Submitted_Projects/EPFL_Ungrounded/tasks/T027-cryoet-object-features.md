---
id: T027
title: "Cryo-ET object features: merged and removed vesicles"
owner: max
status: done
branch: max/T027-cryoet-object-features
depends: [T008, T015]
---

## Goal
Close the two cryo-ET blind spots found in T013: merged vesicles and removed vesicles score like originals (0.52 on
held-out copies, even when seen in training). Each feature needs a reason in the image or a physical prior, and must
pass the damage test before it goes into the copies (T031).

## Done when
- `src/hack/features/cryoet_objects.py`, all higher-is-better, NaN where they do not apply:
  - `oversized_share` (negated): share of label voxels in objects wider than the vesicle prior (about 29 voxels,
    46 nm; Glynn 2025: 45.4 +/- 2.2 nm). A merge makes one object twice as wide.
  - `fit_fail_share` (negated): share of object-slices that fail `cryoet_wall.fit_rings` (radius or residual out of range).
  - `missed_ring_strength` (negated): strength of the strongest ring candidate (`find_candidates`) with no label on it,
    so one clearly missed vesicle counts, not only the share.
- Damage test, pass rule fixed before the run: each feature drops in at least 80% of `merge_vesicles` (for the first
  two) or `remove_vesicle` (for the third) copies, on predictions of tomograms without GT. Results written here.
- Wired into `scripts/cryoet_features.py`; T031 wires them into `make_copies.py`.

## Decisions and pass rule (2026-12-17, fixed before the damage test was run)
- Width cutoff: 44 voxels = 1.5 x the 29-voxel prior = 2 x `cryoet_wall.RADIUS[1]` (the largest circle `fit_rings`
  accepts). Width of an object = largest over its slices of 2 sqrt(2) x the spread along the main axis (= 2r for a ring).
- A fourth feature is declared with the third, so that picking between them is not post-hoc: `missed_ring_mass`
  (negated) = sum over uncovered ring candidates of (strength - `CUTOFF`), counting only those above `CUTOFF`. It moves whenever a strong ring loses its
  label, even when a stronger ring was already missed.
- Pass rule (`scripts/cryoet_objects_damage_test.py`): 42 tomograms without GT, 2 predictions each, each damage 2 times
  per level. A feature passes if its value is strictly lower after the damage in at least 80% of the copies **where the
  damage really happened**, both levels pooled; NaN after the damage counts as a drop.
  - `oversized_share`, `fit_fail_share`: `merge_vesicles` copies with fewer connected components than the original;
  - `missed_ring_strength`, `missed_ring_mass`: `remove_vesicle` copies that lost an object of 500 voxels or more
    (`_remove_objects` picks any component, specks included).
  The share over all copies is reported next to it. Side checks (erode, dilate, miss, add, speckle, shift, strong
  level) are reported, not judged.

## Results (2026-12-17)
Code: `src/hack/features/cryoet_objects.py` (`object_table` per object and object-slice, also for T035;
`object_features`), `cryoet_wall.covered` (moved out of `vesicle_recall`, values unchanged on CryoET001/044),
`scripts/cryoet_objects_damage_test.py`, `tests/test_cryoet_objects.py`, notebook `notebooks/max/09_cryoet_objects`.
All four features are in `scripts/cryoet_features.py` -> `global_score/cryoet_features.parquet` (`global_score.py`
still uses the wall features only).

**Check by eye** (notebook 09, 336 predictions of the 42 tomograms without GT):
- object width median 26 voxels (quartiles 23, 29), 95% under 43. The cutoff of 44 flags 4.6% of objects, holding 14%
  of label voxels. 23% of predictions have none. There is no knee in the curve, so the cutoff rests on the prior.
- widest objects (115-175) are chains of vesicles joined through other slices: real merges in the predictions.
- 44-60 voxels: 9 of 12 are two vesicles drawn as one or a vesicle plus a fragment; 3 of 12 are single large round
  membranes (CryoET004 p240, CryoET003 p263, CryoET043 p129). Known limit: those count as errors.
- failed fits below the cutoff: partial arcs, disc-filled vesicles, labels much thicker than the wall.
- the six strongest missed rings are all clear unlabelled vesicles.

**Damage test** (84 predictions, 1176 copies, `global_score/cryoet_objects_damage.parquet`, 10 min on 20 workers):

| feature | damage | drops (effective copies) | all copies | verdict |
|---|---|---|---|---|
| `oversized_share` | merge_vesicles | 44% of 313 | 42% | FAIL |
| `fit_fail_share` | merge_vesicles | 72% of 313 | 69% | FAIL |
| `missed_ring_strength` | remove_vesicle | 72% of 336 | 72% | FAIL |
| `missed_ring_mass` | remove_vesicle | 98% of 336 | 98% | PASS |

Side checks (strong level): `oversized_share` and `fit_fail_share` drop in 99-100% of `add` and `dilate` copies and
`fit_fail_share` in 87% of `speckle`. Under `erode` they do not drop in 89-95% of copies and their median change is positive (+0.05, +0.04). Likely
reasons, not checked: thinner rings fit better, and eroding cuts thin bridges between merged objects. The
missed-ring features ignore every damage that adds label; `missed_ring_mass` drops in 77% of `erode` copies.

Why the merge features fail. In a separate sample of 60 merges (level 1, other seed, scratch script), `_merge_objects`
mostly does something other than merging two vesicles:
- 32 of 60 bridge a vesicle to a speck, or specks together. `big` = at least 0.2 x the median component size, and the
  median is small when a prediction has many specks. The "fewer components" filter cannot tell these apart.
- 7 of 60 join a vesicle to an object that is already oversized, so the share cannot rise.
- 5 of 60 join two vesicles with no slice in common (2 of 5 become oversized).
- 16 of 60 join two vesicles that share slices, neither oversized before: **14 of 16 become oversized** (width 26 ->
  45-68). The 2 misses join a vesicle to a 500-800 voxel fragment.
So `oversized_share` sees a real merge of two vesicles; the damage mostly produces something else. The verdict above
stands: it was the rule fixed before the run.

Overlap with `vesicle_recall`: under `remove_vesicle` it drops in the same 330 of 336 copies as `missed_ring_mass`,
so for this damage they are redundant. On the 84 originals their Spearman rho is only 0.48, because the mass weighs
each missed ring by its strength and is not a share. `missed_ring_strength` and `missed_ring_mass`: rho 0.95.
`oversized_share` and `vesicle_recall`: -0.50. Predictions that draw more merge more but miss less.

Next (decided: the merge damage was fixed, see the second test below): `missed_ring_mass` goes into the T031
copies. `missed_ring_mass` reads the same ring candidates as `vesicle_recall`, which T015 found unstable under blur, so T031 should check the mass under blur too.
For the merge features, either leave them out, or fix `_merge_objects` (shared file `common/damage.py`: bridge only
objects of `MIN_SIZE` voxels or more that share slices, as touching vesicles do) and run a second damage test under a
rule written beforehand.

## Second damage test, after fixing `merge_vesicles` (rule fixed 2026-12-17, before the run)
`damage._merge_objects` now joins only objects of 500 voxels or more (`VESICLE_MIN`) that share a slice and whose
centres are at most 58 voxels apart (`MERGE_REACH` = 2 x the 29-voxel prior), each vesicle at most once with its
nearest free neighbour. Same script, same seeds, same rule as the first test: drops in at least 80% of the copies
where the damage happened (merge: fewer connected components; remove: an object of 500 voxels or more lost), levels
pooled, NaN counts as a drop. Changing the merge also changes the random draws of the later copies, so all four
features are judged again on the new run. The first run stays reported above (`cryoet_objects_damage_run1.parquet`).

**Result** (`global_score/cryoet_objects_damage.parquet`): the merge now happens in 332 of 336 copies (313 before).

| feature | damage | drops (effective copies) | all copies | verdict |
|---|---|---|---|---|
| `oversized_share` | merge_vesicles | 86% of 332 (mild 74%, strong 98%) | 86% | PASS |
| `fit_fail_share` | merge_vesicles | 98% of 332 (mild 98%, strong 99%) | 97% | PASS |
| `missed_ring_strength` | remove_vesicle | 71% of 332 | 71% | FAIL |
| `missed_ring_mass` | remove_vesicle | 99% of 332 | 98% | PASS |

- `oversized_share` passes on the pooled levels but not at the mild level alone (one merged pair: 74%). Likely
  reason, seen in the first-run sample (7 of 60) but not checked on this run: when one of the two vesicles already
  belongs to an oversized object, the share cannot rise.
- Side checks moved a little, because the random draws changed (e.g. `speckle`: `oversized_share` 50% -> 37%,
  `add` 99% -> 96%), and tell the same story as in the first run.
- For T031: `oversized_share`, `fit_fail_share` and `missed_ring_mass` go into the copies. `missed_ring_strength`
  stays in the feature table but is not used (rho 0.95 with the mass, and it fails). The cryo-ET copies of T015 were
  made with the old merge, so T031 must rebuild them.

## Notes
- Reuse `cryoet_wall.normalise`, `objects`, `fit_rings`, `find_candidates`, and the ring cache in
  `$RESULTS_DIR/max/global_score/rings/` (no new ring search).
- The GT itself drops non-spherical vesicles (organiser answer), so a real but odd-shaped vesicle can look "oversized":
  check by eye on a few objects before trusting the feature.
- `n_objects` and `largest_share` stay context: they measure size, not quality.
