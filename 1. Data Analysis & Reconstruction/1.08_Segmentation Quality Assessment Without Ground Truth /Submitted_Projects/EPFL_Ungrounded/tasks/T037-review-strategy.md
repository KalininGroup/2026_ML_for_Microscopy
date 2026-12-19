---
id: T037
title: "Review strategy: what an expert should look at first"
owner: max
status: done
branch: max/T037-review-strategy
depends: [T011, T013, T035]
---

## Goal
The fourth expected output with no task until now (notes/max_T013_review.md, task B): one ranked list per dataset of
what an expert should check first, and a short rule in plain English that says why.

## Done when
- `review_<dataset>.csv` for the three datasets: rank, volume, prediction, reason, region and its size. Written by
  `scripts/deliverables.py` `stage_review` to `$RESULTS_DIR/max/submission/backup/4_review/` (one tool, one place;
  the copy check writes to `$RESULTS_DIR/max/review/`).
- Two levels, without agreement between predictions:
  1. Which image or volume first: those whose best score is low (even the best prediction looks poor), then those
     whose best two scores are nearly tied (89 of 169 FIB-SEM images within 0.01). This compares scores, not labels.
  2. Which region inside it: regions from the error maps on the picked prediction (FIB-SEM: T011
     `fibsem/review.parquet`, ranked by area per check; 3D: T035).
- A check on copies: damaged regions come out near the top of the list (share of damaged copies in the first 10%).
- The rule written in plain English for the write-up.

## Before starting (added 2026-12-17, after T019, T025, T027 and T029 were merged)
This worktree is at 0e2622c: T019 (PR #10), T025 (#8, #9), T027 (#12) and T029 (#13) are in main. T035 is still
running, so the 3D part waits; FIB-SEM can be done in full now.

FIB-SEM review list changed with T029:
- `$RESULTS_DIR/max/fibsem/review.parquet` and `review.csv` were rebuilt at 12:40 with check 7 (the new map
  `cracks`: dark slits in the lamella with no crack label). 22,629 regions instead of 19,153. Share by check:
  appearance 61% (72% before), edges 16%, cracks 15% (new), sequence 6%, stray 2%.
- The old list is kept as `review_before_T029.parquet` / `.csv`; use the new one.
- Appearance is still the largest share and often comes from the image, not the label: rank it last, as planned.

For the 3D part, once T035 is merged:
- T019 left a per-object list for cryo-ET, `$RESULTS_DIR/max/population/objects.parquet` (27,604 objects, column
  `class`: wrong 3,752, hard_to_see 2,340, typical 21,126, unknown 386; `reason` says why). Its handoff suggests it for
  level 2: wrong first, ordered by `reason`, then hard_to_see.
- Caution: T019's shares follow prediction size within a tomogram (rho 0.81), and its single `evaluate.py` run found
  `wrong_share` nearly unrelated to quality (rho 0.06 with Dice). Use it to point at regions, not to rank volumes.

Level 1 (which image or volume first):
- Use today's frozen combiner scores (`$RESULTS_DIR/max/combiner/<dataset>/`) and keep the score source one setting:
  T033 may choose a different variant later.
- T025 found that the two methods per dataset pick the same prediction in only 12 of 47 cryo-ET ROIs, 13 of 20 placenta
  and 126 of 169 FIB-SEM images. "The methods disagree on the best prediction" is another level-1 signal. It compares
  two scores of the same labels, not the predictions with each other, but check this reading with sam, as for the
  near ties.

Plug into `scripts/deliverables.py` (T025): its `stage_review` already writes `4_review/` (order, reason, regions).
Improve that stage rather than writing a second tool, so the backup submission picks up the new list.

Threads: T031, T033 and T035 run at the same time. Keep this task to about 4, shared with T035.

## Notes
- FIB-SEM can start now (scores and the review list exist); 3D waits for T035.
- Appearance gives 72% of FIB-SEM review regions, many caused by the image rather than the label (T011): read the list
  per check, or with appearance last.
- Agree with sam that "best two nearly tied" is not agreement (it reads scores computed one label at a time).
  Confirmed by sam (2026-12-17): near ties and "two methods disagree on the best prediction" compare scores, each
  computed from one image and one label, so neither is agreement between predictions.

## Results, part 1: FIB-SEM (2026-12-17)
Code: `src/hack/features/review.py` (the rule: `volume_order`, `CHECK_ORDER`, `order_regions`, `review_list`;
score source set once in `REVIEW_METHODS`), used by `scripts/deliverables.py` `stage_review`;
`scripts/review_damage_test.py`; `tests/test_review.py` (5 tests; after the rebase all 40 in tests/ pass).

Outputs in `$RESULTS_DIR/max/submission/backup/4_review/`: `review_<dataset>.csv` (one row per volume and region of
its picked prediction, in order: tier, action, reason, region, size, place) and `volumes_<dataset>.csv` (signals per
volume). The T025 version is kept as `4_review_before_T037/`. FIB-SEM features and maps were rebuilt with check 7
(`--redo`, 9 min): 22,629 regions, all 169 picks unchanged. Cryo-ET and placenta lists were refreshed from cache, still
with the T025 fragment-only regions.

Tiers: FIB-SEM 33 / 79 / 57 (of 169), cryo-ET 9 / 32 / 6 (of 47), placenta 4 / 8 / 8 (of 20). Tier 2 is large in
cryo-ET because the two methods pick differently in 35 of 47 tomograms.

Copy check, level 2 (rule written before the run: pass when the first 10% of the review order holds the damaged spot
at least twice as often as random order). 552 damaged copies of the 169 picked labels (4 draws per image; 124 draws
left the label unchanged, mostly crack damages on labels without cracks), 17,535 regions:
| order | hit at rank 1 | in first 3 | in first 10% |
|---|---|---|---|
| review rule | 52% | 69% | **68%** (95% over look-alike groups: 63-73%) |
| area only (T011) | 22% | 37% | 38% (33-43%) |
| random | 14% | 32% | 31% (28-34%) |
**PASS** (2.2 x random). Some damage kinds pass: blobs (background in lamella 96%, crack in vacuum 95%, crack in bulk
87%, vacuum in bulk 67%; random 10-23%), and mild copies as well as strong ones (64% and 79%). These fail:
- moved boundaries (gis_over_lamella 77% vs random 67%, vacuum_eats_lamella 79/54, lamella_into_vacuum 40/35,
  lamella_eats_gis 39/43): the damage runs along a whole boundary, so many regions touch it and random order
  already hits it; the rule does no better there;
- speckle 26% (found at all in 31%): 100 nm squares are 10,000 nm2, under the 20,000 nm2 floor of the list;
- crack damages (cracks_deleted 57%, crack_as_vacuum 86%): only 14 copies each, too few to tell.

Share of regions that hit, by check: crack_out and forbidden 100% (few regions), stray 36%, edges 23%, sequence 22%,
appearance 7%, cracks (check 7) 4%. Groups 1 > 3 holds; check 7 sits in group 2 but hits less often than appearance.
On these copies that is expected (few crack damages; most check 7 regions are real slits in the image), so the order
is left as written. Moving check 7 after appearance would be a new rule, to re-test with `--seed 1`.

## Results, part 2: cryo-ET and placenta (2026-12-17, after T035 was merged as ec2b348)
Rebased on main (T031 common, T033, T035). `deliverables.py` now builds the 3D maps with T035's checks for the
picked prediction of each ROI, and `stage_review` lists their regions. For cryo-ET it adds T019's objects
(`population/objects.parquet`) of class `wrong` and `hard_to_see` on the picked prediction as regions
(`population_wrong`, `population_hard_to_see`, T019's `reason` in `detail`); they point at objects and never rank
volumes. Lists: cryo-ET 12,769 rows (median 263 regions per tomogram), placenta 15,754 (median 647 per ROI). The
FIB-SEM copy check, rerun after `review_damage_test.py` was extended to 3D, gives the same numbers as part 1, so the
refactor did not change it. Outputs are now named per dataset (`damage_test_summary_<dataset>.csv`, ...).

Check order written before the 3D test (`review.CHECK_ORDER`): cryo-ET: object shape (oversized, fit_fail, fragment),
then label against the wall (precision, completeness, missed_ring, population_wrong), then population_hard_to_see.
Placenta: fragment, then weak_edge.

3D copy check, same pass rule as FIB-SEM. Two changes after a trial of 4 copies per dataset (seed 99, not a result)
and a crash, both before any full run was read:
- 3D damages are applied in one box only (cryo-ET 96 x 96 in-plane, all slices; placenta 128 x 128 x 32 slices),
  centred on a random label voxel. Without it, erode, miss, add, speckle and dilate spread over the whole volume, and
  random order hit the damage in 100 % of copies;
- the placenta crop (96 slices, as T035) is centred on the label, not the volume: the picks of WL006 and WL007 have
  no label in the central slices.

| dataset (copies) | order | hit at rank 1 | in first 3 | in first 10% | verdict |
|---|---|---|---|---|---|
| cryo-ET (338, 8 per tomogram) | review rule | 34% | 47% | 80% (76-85%) | **FAIL** |
| | size only | 33% | 46% | 79% | |
| | random | 10% | 26% | 70% (66-74%) | |
| placenta, rule 1 (159, seed 0) | review rule | 13% | 23% | 60% (49-70%) | **FAIL** |
| | size only | 25% | 43% | 74% | |
| | random | 14% | 29% | 66% | |
| placenta, rule 2 (160, seed 1) | review rule = size only | 23% | 39% | 71% (62-80%) | **FAIL** |
| | random | 16% | 32% | 68% (62-74%) | |

- Cryo-ET: the order finds the damage first about 3 times as often as random (34% vs 10% at rank 1), but the
  first-10% measure is saturated. A tomogram's list has about 250 regions and a damage box touches several of them,
  so random order already reaches 70%, and twice random is out of reach. The rule was written for FIB-SEM, where
  random is 31%; for 3D it could not pass, and that is reported, not reworded. The group order adds nothing to size
  alone. Merged vesicles come out on top (100% in the first 10%, random 31%: the one kind that passes). Removed
  vesicles are found worst (45%; `missed_ring` hits in 3% of its regions).
- Placenta: rule 1 (fragments first) did worse than random. The picked labels carry hundreds of small fragments away
  from any damage, so listing them all first pushed the damage down. Rule 2 (both checks in one group, largest first)
  was written after seeing that and tested on fresh copies (seed 1): no worse than random, hardly better (71% vs 68%;
  23% vs 16% at rank 1). Placenta level 2 is therefore a weak pointer; level 1 (which ROI first) does not depend on it.
- T019 objects are not in the 3D test (they are not remade on copies).

## The rule, in plain English (for the write-up)
Look first at the images or volumes where even the best prediction scores in the lowest fifth of the dataset: there
the label itself probably needs fixing. Next, those where the score cannot choose: the best two predictions score
almost the same, or our two scoring methods pick different ones; there the expert only has to choose between two
predictions. Every score is computed on one image and one prediction alone; no two masks are compared. Inside each,
look at the flagged regions of the chosen prediction: first those found from the label alone (layer order, stray
pieces, cracks outside the lamella), then those where the label disagrees with nearby image edges or misses a dark
slit, and last those where a class looks unlike itself, which often comes from the image. Within each group, largest
first. On damaged copies of our own FIB-SEM labels, the damaged spot was in the first tenth of this list in 68% of
copies, against 31% for a random order and 38% for largest-first alone. It does not help for boundaries moved along
their whole length, and it misses damage smaller than 0.02 um2. In cryo-ET the list starts with object shape (objects
too wide for one vesicle, slices where no circle fits, fragments), then the label against the dark vesicle wall; there
the first region is the damaged one about three times as often as at random (34% vs 10%), and merged vesicles always
come out near the top. In placenta the regions are simply listed largest first; on damaged copies this does little
better than a random order, so there the list says where problems are, but not well which one to look at first.

## Still open
- sam: confirm that "best two nearly tied" and "the methods disagree" are not agreement between predictions (both
  compare scores of the same labels, never two masks).
- T033's choices (placenta `equal_rank_v2`, FIB-SEM `d2_v1`) are not yet in `deliverables.METHODS`, so the review
  still reads today's scores; `review.REVIEW_METHODS` is the one place to change once they are.
- FIB-SEM check 7 hits less often than appearance on copies (4% vs 7% of regions); moving it after appearance would be
  a new rule, to re-test with `--seed 1`.
- Byte-identical predictions (placenta WL010, WL011, WL019) get equal scores; none is today a pick tied with its own
  copy, but if one were, "choose between" would name two identical files.
