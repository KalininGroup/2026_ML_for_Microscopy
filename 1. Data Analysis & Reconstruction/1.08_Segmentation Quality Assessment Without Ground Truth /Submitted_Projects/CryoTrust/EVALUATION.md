# CryoTrust offline evaluation

## Reproduce an experiment

Run the following commands from the repository root. Use Python 3.10+ with pip and venv. On Windows use `py` and substitute `.venv-demo\Scripts\python.exe` for the environment interpreter. Choose new output folders for every run.

```sh
python3 demo.py --verify-images --freeze outputs/run-01
python3 demo.py --check-snapshot outputs/run-01
.venv-demo/bin/python evaluation_report.py outputs/run-01 dataset3/key.csv outputs/evaluation-01
.venv-demo/bin/python -m unittest discover
```

The first command builds the environment, reads the manifest and extracted TIFFs, and freezes rankings and review queues. The second independently regenerates the exports and checks source, environment, image and table hashes. Only the third reads reference labels. Open `outputs/evaluation-01/dashboard.html` directly in a browser. No external scripts, services or network requests are needed to view it.

- **New team methods** follow [the integration contract](INTEGRATION.md). Include the same `--bundle PATH` in both demo commands. Record versions and scoring rules before looking at evaluation results. An imported measurement alone does not define a new ranking.
- **Review budget** defaults to 20% per group, rounded up. Supply `--review-fraction 0.1` to the report command to explore another predeclared budget. The queue order is fixed before evaluation.
- **One method** can be checked with `.venv-demo/bin/python evaluate.py outputs/run-01/contrast/ranking.csv dataset3/key.csv`. This retains the legacy tuple of correct unique winners, first-place ties and total count. Only the single-file command allows a subset against a larger key for legacy sample runs.

## Reproduce the retrospective Dataset 3 split

Use the full extracted dataset. Use the same base run for the first three commands and choose fresh destinations. A previously generated research bundle also works if the full-precision scores match recomputation.

```sh
python3 demo.py --research-bundle outputs/research
python3 demo.py --bundle outputs/research --grouped --freeze outputs/grouped
python3 demo.py --bundle outputs/research --check-snapshot outputs/grouped
.venv-demo/bin/python evaluation_report.py outputs/grouped dataset3/key.csv outputs/grouped-report
```

The first three commands run without the key. The freeze includes `split.csv` and `trials.csv` in the checksum manifest. The checker regenerates both from the original TIFFs. The evaluator rejects changed tables, inconsistent IDs or depths, groups crossing partitions, or a split that differs from the seeded allocation. The offline companion can replay the frozen evaluation. Regenerating the split requires the full viewer and dataset.

Following [Chelsea Zhao’s split study](https://github.com/rulangyuezhao-cmd/microscopy-hackathon-3-1.8/blob/19c85b6/experiments/visible_damage/split_check.py), sort by image ID, downsample raw SEMs to 96 × 64 using BOX averaging and correlate centered, unit-normalized 88 × 58 windows. Take the maximum over both directions and all integer shifts up to four columns and three rows. Keep connected components at similarity ≥ 0.93 together. Shuffle groups with seed 18169 and select the first whole-group subset with 51 images including eight 16-bit images. The other 118 form development.

In `selection.csv`, compare six fixed rules by development unique wins, then guaranteed top two, then the original rule order. B is scaled Boundary Blend, V is negative scaled vacuum SD, P is scaled peer Dice and A is negative scaled vacuum area fraction.

| Rule | Formula |
| --- | --- |
| boundary | B |
| standard | 0.6 B + 0.4 V |
| high_vac | 0.2 B + 0.8 V |
| three_way | 0.5 B + 0.4 V + 0.1 P |
| equal | (B + V + P) / 3 |
| vac_area | 0.6 B + 0.4 A |

Use the dashboard’s image group selector for development, validation and their bit-depth subgroups. The six-rule comparison stays separate from the eight viewer methods. Earlier feature design used all released images. Similarity groups approximate related acquisitions. Treat this as a retrospective check and avoid changing weights based on validation performance.

## Inspect the supervised selector

The offline dashboard opens with Chelsea Zhao’s pairwise selector from
[revision d371c73](https://github.com/rulangyuezhao-cmd/microscopy-hackathon-3-1.8/blob/d371c7383ceb2413d28bbc74fb20a463df89bcc5/PROOFREAD-RANKING.md).
For four anonymous candidates, the highest learned preference identifies the proposed proofread mask. A ridge model assigns the remaining three sources. The matrix rows show true sources and columns show predictions. Select a cell to inspect the direction of an error.

| Grouped folds | Proofread first | Proofread in top two | Four sources correct | Individual sources correct |
|---|---:|---:|---:|---:|
| 20 | 156/169 | 169/169 | 128/169 | 582/676 |
| 10 | 156/169 | 168/169 | 131/169 | 587/676 |

The first column of the 20-fold matrix accounts for 13 misses. Eight were M3, four M2 and one M1. The reverse human-to-M3 cell is three. The all-four count comes from frames with zero errors. The earlier joint assignment identified 140 proofread masks and all four sources on 117 frames.

**Three model candidates only.** Exclude the proofread mask before computing candidate features. In 10 grouped folds, the selected mask had the highest mean intersection over union (mIoU) on 108/169 frames and fell within one percentage point of the best on 161/169. The complete ordering matched on 99/169. Selected masks averaged 97.06% mIoU versus 97.44% for the best available masks in hindsight. This panel stays on 10 folds when the source matrix changes.

### Replay using the source package

The published four-mask matrix and headline counts were reproduced from the released TIFFs. The frame error histogram, full 10-fold matrix and rank counts come from this replay. The original per-frame fold file was unavailable. The replay reconstructs folds using the team’s identity trial procedure with seed 18169, keeping 67 similarity groups intact and balancing frame counts and 16-bit counts. It uses only image IDs, group IDs and bit depths from the verified split. The separate 118/51 partition does not define these folds.

After generating the grouped snapshot above, run the following from the source checkout or extracted source package with Python 3.11. Supply the released training key locally in the dataset directory. The validation script fits only on training folds and prints aggregate counts.

```sh
python3.11 -m venv .venv-selector
.venv-selector/bin/python -m pip install -r requirements-selector.txt
.venv-selector/bin/python selector_validation.py dataset3 outputs/grouped/split.csv
```

Building the dashboard checks the pinned summary in `source_benchmark.json` and requires matching decoded pixels, reference digest and cohort counts. The viewer never loads this summary. The report contains no per-frame source labels. These are development estimates on the same released 2D FIB-SEM images used during method design. Similarity grouping alone cannot demonstrate independent specimens or performance on new acquisitions.

## Compare performance by bit depth

Open **Performance by bit depth** in the generated offline dashboard. Choose a partition and a measure. Each method shows the observed count and denominator for both depths on the same 0–100% scale. Select a method row to update the report’s inspected method. The main chart keeps its own image group.

The panel appears only when both bit depths are available. Grouped snapshots offer separate development and validation views. The eight 16-bit validation images represent a subset of the 28 released 16-bit images. Avoid inferring that bit depth caused a difference or using the validation results to tune weights.

## Inspect 16-bit validation cases without a key

From the full source checkout or source package, use the verified split above and the extracted TIFFs. Choose new output paths outside the frozen snapshot.

```sh
.venv-demo/bin/python bit16_validation.py dataset3 outputs/grouped/split.csv outputs/bit16/scores.csv --gaps-csv outputs/bit16/gaps.csv
```

Nuh Enes’s diagnostic checks split membership, then scores only the 51 validation images. It reads no answer key. The four methods are contrast, Boundary Blend, Chelsea 50/40/10 and Combined. In the CSVs, `chelsea_50_40_10` corresponds to the viewer’s `chelsea_three_way` and `combined` corresponds to `score`.

- `scores.csv` has 128 rows covering eight 16-bit images, four methods and four masks. The component columns always explain Chelsea’s formula. Sum the boundary, vacuum and peer contributions to recover its centered score.
- The optional `gaps.csv` has 204 rows covering all 51 validation images and four methods. The raw gap is the difference between the top two scores. The relative gap divides it by the four-score range and is zero for a range at or below 1e-12.
- `tied_first` flags the entire image and method if two or more candidates are within 1e-12 of the leader. Display ranks break exact ties in A–D order. A large gap can result from scaling a small vacuum difference. It does not establish confidence or accuracy.

## Leave-one-group-out validation

The grouped command above also evaluates each of the eight frozen ranking methods once per similarity group. On Dataset 3 there are 67 groups, so each method has 67 folds. Every image appears in exactly one test fold per method. Each score uses only that image and its candidate masks. No model is fitted, no weights are selected on the other groups, and the six-rule development comparison remains separate. The original 118/51 split stays intact.

Open **Leave-one-group-out validation** on the dashboard. Its depth selector spans the entire dataset. The original validation quota of eight 16-bit images excludes both nine-image groups. Taking every group in turn covers all 28 such images across seven groups. The 8-bit subset covers 141 images across 60 groups.

- **By image** pools held-out counts, reproducing the original full-set or depth-specific metrics.
- **By group** averages the corresponding within-group rates, giving a singleton and a nine-image group equal weight. The `macro_` columns cover unique first, guaranteed top two, tied leads and mean reciprocal rank. A depth slice includes only groups represented at that depth.
- **Interpretation**. Similarity is a proxy for related images. Earlier research used this dataset, so these retrospective results cannot establish performance on unseen acquisitions. Keep the weights fixed when interpreting them.

## Inspect the three scoring components

Use **What changes the 50/40/10 ranking?** in a grouped report. The table opens on all 16-bit images. Switch to **validation 16-bit** to inspect the eight-image subset, then compare with 8-bit and development results. Each image counts once. Use the leave-one-group-out table above for equal group weighting.

Before reading the key, the evaluator recovers normalized boundary evidence B, vacuum uniformity V and peer Dice P from the frozen trial columns. It uses B directly, V = (high_vac − 0.2 B) / 0.8 and P = 3 equal − B − V. It checks both the standard and three-way scores within `1e-12`. The original row always uses the saved three-way score. Single terms use their normalized values. Removing a term retains the two remaining weights without fitting or rescaling.

The table counts unique first places, guaranteed top-two placements and ties using the same absolute tolerance. A change counts any difference in the set of leaders. Gains and losses count changes in unique recovery of the proofread mask compared with the original. Compare gains **and** losses, since the same term can help some images and hurt others. The seven rows are retrospective diagnostics and never enter method selection, the viewer queue or the blind rankings.

## What is measured

The task is recovery of the human-proofread candidate among four masks. This is a proxy for preference. It cannot establish pixel accuracy, clinical validity or optimal mask quality. The application never trains on the key.

| Quantity | Definition |
| --- | --- |
| Selected score | Use `method_score` with the declared direction. Legacy rankings without any method fields use higher `score`. The original combined column in a method export is preserved for context. |
| Strict top one | The reference has the unique best score. All ties remain in the denominator. |
| Guaranteed top two | The worst position of the reference within its tied group is at most two. |
| Tie rate | Images with multiple equal best scores divided by all images. Equality uses stored numeric values before display rounding. |
| Expected hits | Uniform credit across positions in the reference's tied group. A three-way tie at the top receives 1/3 top-one and 2/3 top-two credit. |
| Mean reciprocal rank | Average of 1/rank over reference tie positions, then across images. A tie spanning ranks 1 and 2 contributes 0.75. |
| Interval | Descriptive 95% Wilson interval for strict wins treating images as independent. Shared specimens or acquisitions could make it too narrow. |
| Review capture | First K queue entries containing a wrong unique pick or tie divided by all such entries. Wrong unique picks and ties are separately counted. Uniform random review expects K times the overall non-win fraction. |
| Gap | Absolute first-to-second separation in that method's units. Tied leads retain their raw gaps and are excluded from the median split for unique leads. A large gap is not calibrated confidence. |

New `reference-v1` exports use `tie_atol=1e-12` for Combined, Boundary contrast, Boundary Blend and Chelsea 50/40/10. The other methods retain exact equality. Compare each score directly to the leader when counting first-place ties. For evaluation, use higher-is-better utilities. The reference's worst rank counts utilities at least as high as the reference minus tolerance. Its best rank is one plus the number whose utility minus tolerance exceeds the reference. This avoids chaining across adjacent scores. Earlier snapshots with only `tie_atol` apply tolerance to the leading group alone. Snapshots without either field use exact equality throughout.

A manual flag indicates no lamella in any candidate. These cases stay in the denominator with their original ranking and are reported separately. For each subgroup the original queue is filtered first. Acquisition groups and bit-depth groups overlap. Do not sum across them.

## Integrity and interpretation

The offline command checks all declared table hashes, IDs, candidate slots, ranking order, direction, gaps, first-place ties, queue order, case metadata and reference coverage. It rejects non-finite scores, ambiguous keys and inconsistent tables. Checksums detect changes relative to the supplied manifest. Keep its trusted original with the run.

| Output | Use |
| --- | --- |
| `dashboard.html` | Aggregate interactive comparison, reference ranks, batch and bit-depth summaries and SVG chart downloads |
| `metrics.csv` and `gaps.csv` | Overall and subgroup metrics and within-method gap analysis |
| `components.csv` | Grouped reports only. Seven component comparisons across nine overlapping cohorts. No image IDs or reference labels. |
| `logo.csv` | Leave-one-group-out summaries for each method overall and by depth, with pooled and equally weighted rates |
| `private/logo_folds.csv` | Internal per-group results. `other_n` counts images outside the fold. Singleton groups can reveal individual outcomes. |
| `report.json` | Revision, source hashes, frozen manifest fingerprint, key fingerprint, budget and report output hashes |
| `private/cases.csv` | Internal case outcomes in queue order. Use after the blind predictions are frozen. |
| `private/highlights.csv` | Internal examples of wide-gap misses, ties, high disagreement, hits and missing lamella where available. Equal maxima follow queue order. |

Keep the entire evaluation directory outside the viewer. Never supply case outcomes, reports, the key or the origin index to scoring code. Share only reviewed aggregate exports. The released set is exploratory. Select the final method with the team, lock the parameters, and use independent held-out data for claims about generalization.

For a second implementation check on the six original evidence columns, run `.venv-demo/bin/python benchmark.py outputs/run-01/score/ranking.csv dataset3/key.csv`. Compare the first three counts for each method against the all-image report. A code cross-check is separate from an independent scientific review.

## Compare methods on the same images

Choose **Inspect method** for the baseline and a second method for the alternative. **Image group** filters both. The transition matrix always describes strict first-place outcomes, independent of the chart metric. Each row is the original outcome and each column the new outcome.

`paired.csv` contains all ordered method pairs for the full set, each batch and each bit depth when two or more methods exist. Rows join by image ID across methods. A gain moves a wrong pick or tied lead to a unique win. A loss moves a unique win to either other state. Net equals gains minus losses. The nine cells sum to the cohort size. Use the private case table to investigate individual differences. Never join these outcomes back into the viewer.

For a separate evaluation companion, run this from the checkout after generating the report.

```sh
.venv-demo/bin/python package_evaluation.py outputs/run-01 outputs/evaluation-01 outputs/CryoTrust-evaluation.zip
```

This archive contains the evaluator, frozen prediction tables and aggregate outputs. It excludes the key and case-level evaluation. Inspect all imported columns, descriptions and source permissions before distributing. Regenerate a fresh snapshot and report after changing viewer sources. The experiment ID tracks the viewer revision through its file hashes.
