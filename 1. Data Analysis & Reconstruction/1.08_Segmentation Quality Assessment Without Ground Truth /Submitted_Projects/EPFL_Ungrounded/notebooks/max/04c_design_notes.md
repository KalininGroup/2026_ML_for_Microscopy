# Design notes, 2026-12-15 (max)

Notes from the design discussion that produced `04_design_space`, `candidate_tasks.md` and
`04b_subset_ranking.py`, all on branch `max/T003-design-space`. For max and sam, before choosing tasks.

## 1. What is on the branch

- **`candidate_tasks.md`**: 10 candidate tasks, C1 to C10, each with a goal, output, "done when", size,
  priority and dependencies, plus the decisions to take with sam first. Real task ids (odd for max, even
  for sam) wait until the split is agreed.
- **`04_design_space`** (.ipynb and .py twin). Outputs are stripped on commit: run it once (about a minute,
  needs the data; results are cached in `results/<user>/design_space/`). It contains:
  - a pipeline diagram: inputs, then the three kinds of evidence, error maps, a score, a ranking and the
    review priority. The ground truth appears only in the evaluation row;
  - a grid of datasets against the three kinds of evidence (agreement, label vs image, shape and
    structure prior), showing what works, what partly works and what is untested;
  - the two caveats below, recomputed from the data;
  - a chart of how much ground truth each dataset has;
  - tables: 12 candidate measures (M1-M12), the outputs with how each is evaluated (E1-E4), and 10 risks.
- **`04b_subset_ranking.py`**: the test of the subset and trimming ideas (section 3). Run with
  `uv run python notebooks/max/04b_subset_ranking.py` (about 30 s once the vote patterns are cached).

### Getting the branch at another location

```
git fetch origin
git worktree add ../Hackathon_for_Microscopy_3-T003 max/T003-design-space
```
If that location already has a worktree on this branch, run `git pull` there instead.

Merge status when pushed (2026-12-15): the branch sits directly on top of main (ahead, 0 behind), so it
would merge by just moving main forward. No conflicts with main or with `max/T001-first-look`, which is
already fully in main and can be deleted. Sam had no branches on the remote yet.

## 2. What the data showed (notebook 04, section 3)

- **The 3D predictions look like synthetic damage of the ground truth.** On cryo-ET, 20 of the 40 unique
  predictions only miss voxels (precision 1) and 10 only add voxels (recall 1). The other 10 make both
  kinds of error, and they are the speckled ones. On placenta, 12 of 18 only miss, and the other 6 are
  close to that. Real models rarely behave like this.
- **Agreement separates good from bad, but does not reliably rank the good ones.** It splits the good and
  bad cryo-ET predictions cleanly. Among the good ones, the most-agreeing prediction is the best in only
  2 of the 5 tomograms, and in neither placenta volume. With 4 or 5 good predictions per volume, a single
  correlation means little, so the notebook reports every volume. This is the main argument for the
  image-based and shape-based signals.
- **Contract point (decision 4 in `candidate_tasks.md`).** `score(image, label) -> float` cannot express
  agreement, which needs every prediction of a volume, and cannot return an error map. Proposal:
  `score_volume(image, preds) -> (scores, maps)`. CONTRACTS.md is shared, so this needs both of us.

## 3. Can subsets or trimming rank the good predictions? (`04b_subset_ranking.py`)

The ideas tested:
1. **Subsets**: build the consensus of random groups of 2, 4 or 8 predictions, and see which predictions
   push the consensus towards the best result.
2. **Negative feedback**: repeatedly remove the worst-scored prediction and recompute the consensus.

**How it was tested.** Each voxel's votes across the predictions, plus the ground truth, form one bit
pattern, and there are at most 2^11 patterns. Counting the patterns once per volume makes every subset
exact and cheap, so all subsets were used instead of random samples (all 28 pairs and all 70 groups of 4
out of 8). A prediction's *contribution* is how much including it improves the consensus of the subsets
it belongs to. Without ground truth, "improves" means the subset's consensus agrees better with the vote of
the remaining predictions. The ground-truth version is a diagnostic only. The ground truth is used here
only to judge the methods, never inside them.

**How well each method orders only the good predictions (Dice > 0.85)**, Spearman's rho per volume:

| method | 008 | 020 | 024 | 030 | 042 | WL011 | WL019 |
|---|---|---|---|---|---|---|---|
| agreement (current baseline) | 0.4 | -0.6 | -0.4 | 0.8 | 1.0 | 0.3 | 0.32 |
| subsets of 2, no ground truth | 0.4 | -0.2 | 0.2 | 0.4 | -0.6 | 0.8 | 0.29 |
| subsets of 4, no ground truth | -0.26 | 0.63 | -0.11 | 0.26 | 0.32 | 0.6 | 0.39 |
| subsets of 4, judged with the ground truth (diagnostic) | 0.4 | 0.4 | 0.8 | 0.4 | -0.6 | 0.7 | 0.79 |
| drop the worst until half remain | -0.4 | -0.8 | -0.8 | 0.4 | 0.4 | 0.5 | -0.18 |
| STAPLE (estimates each prediction's error rates) | 0.4 | 0.4 | 0.8 | 0.8 | -0.6 | 0.5 | 0.04 |

**How close each consensus is to the ground truth (Dice)**, against the spread between the good predictions:

| volume | best single | vote of all | vote after dropping the worst | vote of the good only | spread among the good | n good |
|---|---|---|---|---|---|---|
| CryoET008 | 0.888 | 0.953 | 0.748 | 0.933 | 0.024 | 4 |
| CryoET020 | 0.883 | 0.946 | 0.841 | 0.945 | 0.015 | 4 |
| CryoET024 | 0.878 | 0.952 | 0.825 | 0.935 | 0.017 | 4 |
| CryoET030 | 0.900 | 0.969 | 0.853 | 0.948 | 0.048 | 4 |
| CryoET042 | 0.884 | 0.966 | 0.869 | 0.952 | 0.019 | 4 |
| WL011 | 0.912 | 0.926 | 0.905 | 0.944 | 0.025 | 5 |
| WL019 | 0.936 | 0.942 | 0.896 | 0.949 | 0.084 | 7 |

### Why it fails

- **Dropping the worst predictions makes the cryo-ET consensus worse**, by 0.10 to 0.20 Dice. The good
  cryo-ET predictions only miss voxels. The "bad" ones (supersets and speckled) add voxels exactly where
  the good ones miss. The vote works because these opposite errors cancel. Remove the bad ones and the
  consensus becomes an intersection of predictions that all miss voxels. The bad predictions carry information.
- **Contributing to a good consensus is not the same as being good.** Even judged with the ground truth,
  subset contribution finds the best prediction in only 4 of 7 volumes. A superset that fills gaps
  improves a vote without being a good prediction itself.
- **The reference is not accurate enough.** The best consensus is about 0.95 Dice from the ground truth,
  an error of about 0.05, while the good predictions differ by only 0.015 to 0.05. You cannot order
  predictions more finely than the error of the reference you compare them with. This holds for any
  method built only from the predictions, STAPLE included.
- **The test itself is weak.** With 4 good predictions per volume, rho takes only a handful of values,
  and a random order hits a perfect 1.0 one time in 24. None of these numbers is significant, agreement's
  included.

### What this means for the design

- **The fine order among the good predictions has to come from outside the predictions**: the image (edge
  evidence, C6) or shape (C4).
- **An honest output is a ranking in tiers.** Clearly good and clearly bad groups, ties inside a tier. Still
  useful for review: "any of these 4 will do".
- **The ideas are still useful elsewhere:**
  - leave-one-out influence for error maps: where removing one prediction changes the consensus, that
    region depends on that prediction alone, a good place for review;
  - trimming helps on placenta (vote of the good only: 0.944 and 0.949, against 0.926 and 0.942 for all).
    Whether it helps depends on whether the errors cancel: another dataset-specific difference for the grid.
- **A shortcut to avoid.** Among predictions that only miss voxels, the largest is always the best (simple
  arithmetic). Guessing which predictions are subsets and picking the biggest would "win" on this data and
  teach nothing about real models.

## 4. Open doubt: is Dice the right yardstick?

All of section 3 judges methods by Dice to the ground truth, and we already felt Dice is a poor measure
here. Dice counts voxels, so it hides several kinds of error. Caveat B and the subset test may partly
measure Dice's blindness: a "spread of 0.02" may be the yardstick being blind, not the predictions being
equivalent.

- **Vesicles**: one missed vesicle out of hundreds barely moves Dice, nor do merged or split vesicles. An
  object-level measure would show these: vesicles found, missed, merged, split.
- **Placenta**: tissue Dice is high even for a noise-blob prediction (0.89). The mean of tissue and
  background Dice, or a boundary-distance measure, separates better.
- **FIB-SEM**: cracks are 1-2 px lines, so Dice on them is mostly edge pixels. A boundary measure with a
  1-2 px tolerance fits better.

## 5. Next

- Decide with sam which yardstick to use per dataset (proposed as decision 5 in `candidate_tasks.md`).
- Rerun caveat B and the subset test on cryo-ET with an object-level measure (cheap: each blob can be
  matched to the ground truth directly).
- Possibly add section 3 to notebook 04, under caveat B, so it sits next to the figures.
