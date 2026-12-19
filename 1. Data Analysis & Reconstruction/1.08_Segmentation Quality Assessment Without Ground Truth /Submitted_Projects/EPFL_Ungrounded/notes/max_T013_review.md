# T013 review for the morning session (2026-12-17, 09:00)

For max and sam, before any result is generated or reported. Written at the end of the evening session of
2026-12-16. Nothing here has been checked against the key.

## What T013 is, in one paragraph
Each prediction gets one score from its quality features. The weights are learned by a small model that tells our
own predictions (originals) apart from copies we damaged on purpose. The model is shallow (trees of depth 2), and a
better value on a quality feature can never lower the score. Once fitted, the model is frozen and scores one row at
a time, so it runs unchanged on the hidden FIB-SEM set. For FIB-SEM, the pick for an image is the slot with the
highest score.

## The rules max set, and how the code keeps them
| rule | how it is kept |
|---|---|
| No ground truth, no `key.csv` in any weight or choice | No T013 code reads them (checked by grep). `evaluate.py` has not been run for T013. |
| Key used once, at the end, only when max says so | Not run. Nothing is tuned after it. |
| Weights come from copies of our own predictions | `combine.fit` needs a `target` column, which comes from the copy kind, never from quality measured against GT. |
| Score of one prediction depends on that prediction only | `Combiner.score` reads one row. The frozen model does not change with the test set. |
| One model per dataset, FIB-SEM first | `--dataset` in `scripts/combine_scores.py`; one model folder per dataset. |
| No push | Two commits on `max/T013-combiner` (5b9b365, 6be7a97), plus the commit with this note. Not pushed. |

## Choices made without you (please check each one)
| # | choice | where | why | to discuss |
|---|---|---|---|---|
| 1 | Model settings: depth 2, at most 6 leaves, learning rate 0.05, 200 trees, at least 20 rows per leaf, L2 1.0, no early stopping | `combine.DEFAULTS` | Small and slow on purpose; picked, not tuned | Tuning them on copies is allowed (no GT), but it is still tuning to our own damage mix |
| 2 | Classes balanced | `fit` | There are many more damaged copies than originals | Without it the score leans towards "damaged" |
| 3 | Columns that are all NaN or constant in training are dropped | `combine._usable` | They cannot be split on | A feature may be absent in training but present on the hidden set: it is then ignored |
| 4 | A column missing at scoring time is treated as NaN | `combine._matrix` | So a missing feature does not crash the run | It is silent apart from a warning in the script |
| 5 | The frozen model is fitted on all copies; the checks use held-out folds | `cmd_fit` | Usual practice | The check numbers describe the fold models, not the frozen one |
| 6 | Equal-weight baseline is `EqualRank` (mean percentile of each feature among the originals), not sam's geometric mean | `combine.EqualRank` | FIB-SEM features are penalties at or below 0, so a log or geometric mean does not apply | Does sam agree it is the same spirit? |
| 7 | **Exact ties in the combiner score are broken by the equal-rank score** (weight 1e-6) | `combine_scores.py`, `TIE_EPS` | With depth-2 trees the scores take few values: in the scratch run the best two slots tied exactly in 60 of 169 images, and breaking ties by slot name gave A 31 and B 22 of those picks | Is the tie rate itself a sign that the model is too coarse? |
| 8 | Checks report `pair_acc`: the share of an original's damaged copies that score below it, ties counting half | `combine_checks.pair_accuracy` | Closest thing to picking that needs no GT | A `wrong_image` copy has no original of its own: it is compared with the median original of its volume (T015's suggestion) |
| 9 | `nuisance_drop`: the original's score minus that of an image-only copy; should be near 0 | `combine_checks.nuisance_drop` | Shows whether the score punishes changes that are not errors | |
| 10 | Permutation importance is measured on the training rows | `cmd_fit` | Cheap | It overstates; held-out importance would be fairer |
| 11 | Spectral cross-check: weights from the rank correlations between features (leading eigenvector, diagonal refitted), signs kept, pairs seen fewer than 20 times count as uncorrelated | `combine_checks.spectral_weights` | No copies, no target | Penalty features that are 0 for most labels correlate poorly, so their weights are small |
| 12 | Partial dependence curves are averaged over the originals, on a grid over all copies (1st-99th percentile), split by the most important context column that gives 3 bins | `_pdp_figure` | On originals alone most penalties are always 0, so the curves were empty | |
| 13 | For 3D, the predictions scored are the originals rows of the copies table | `cmd_score` | Their features are computed in exactly the same way | |
| 14 | Overnight: each dataset is fitted, frozen and scored as soon as its copies table from T015 is stable for 3 minutes, and refitted if the table changes | `scratchpad/overnight.sh`, logs in `$RESULTS_DIR/max/combiner/overnight_<dataset>.log` | You asked for the plan to go on overnight | Output only; nothing is reported or compared with the key |

## What looks odd so far (scratch table only: not results)
The scratch table has 60 images, label damages only, and each image as its own group. It has no look-alike groups,
image-only copies, misregistration or wrong-image copies. So these are warnings, not findings.
- **It learns our damages more than quality.** When a damage is held out of training, the share of its copies
  scored below their original drops: vacuum blob inside the lamella 0.99 -> 0.56, lamella grown into vacuum
  0.85 -> 0.50. This is the main risk in the draft, and the T015 copies are meant to reduce it.
- **Removed cracks are not caught even when seen** (0.50 seen, 0.39 unseen). Either no feature reacts to missing
  cracks, or removing cracks makes a label look cleaner. T011 noted that deleted cracks raise `dark_lamella`.
- **The score is close to a step on `crack_outside_share`:** any crack outside the lamella sends it near 0. That is
  the trace of one damage function (a crack blob put in vacuum).
- **Trained and spectral weights disagree** (rank correlation -0.21 over the quality features).
- **Many near-ties:** 105 of 169 images have their best two slots within 0.01 of each other.
- Possible leak in the folds: a `wrong_image` copy carries a label from another group. If that label's own
  original is in the training fold, the folds are not fully separate. It is small, but worth knowing.

## First real fit: placenta (T015 copies, 2026-12-16 23:45)
7656 copies of 200 predictions in 20 volumes, all five copy kinds. Model in `$RESULTS_DIR/max/combiner/placenta/`.
Numbers are on held-out copies, never on the GT.
- Held out by volume: original ranked above its own bad copies 0.94 (combiner) against 0.67 (equal ranks);
  image-only copies cost nothing (`nuisance_drop` about 0).
- Leave one out is far healthier than on the FIB-SEM stand-in: unseen damages lose 0.01-0.09 (misregistration
  0.87 -> 0.82, wrong image 0.99 -> 0.98). Weak spot: a **mask grown too large** (`dilate` 0.67 seen, 0.53 unseen),
  the same bigger-is-better trap T010 found with texture. Likely cause (T015's reactions table): `frag_share`
  *rises* under dilate because new tissue joins fragments, and the monotone +1 constraint makes that count as
  better. To discuss: drop `frag_share` for placenta, or move it to context (no constraint).
- The score rests on `edge`, then fragment share. The spectral cross-check gives the opposite order (rho -0.80): it
  favours the five fragment and component counts because they agree with one another, which measures redundancy,
  not reliability. Treat it as a weak check.

## Overnight fits: FIB-SEM and cryo-ET (T015 copies, 2026-12-17 07:55)
Models in `$RESULTS_DIR/max/combiner/<dataset>/`. Numbers on held-out copies, never on the GT or the key.

| | FIB-SEM | cryo-ET | placenta |
|---|---|---|---|
| copies (predictions, fold groups) | 17159 (676, 74) | 19082 (376, 47) | 7656 (200, 20) |
| original above its bad copies, combiner | 0.98 | 0.96 | 0.94 |
| same, equal ranks | 0.86 | 0.66 | 0.67 |
| all label damages held out of training | 0.90 -> 0.63 | 0.82 -> 0.67 | 0.84 -> 0.81 |

FIB-SEM:
- **Still learns its damages.** Held out, these fall to chance: background in the lamella 0.91 -> 0.50, vacuum
  blob in the bulk 0.94 -> 0.57, lamella grown into vacuum 0.73 -> 0.55, lamella eating the GIS 0.72 -> 0.57.
- **Deleted cracks are never caught** (0.51 even when seen): no feature notices a missing crack.
- **Blur is a tell.** Blurred copies score *higher* than their originals (by 0.23 when seen), because every blurred
  copy has target 1. The model spent capacity on a trace of our copies. Probably harmless on real images, but
  worth stating.
- **Picks hang on small margins:** in 89 of 169 images the best two slots are within 0.01 (median gap 0.006). For
  task B, these are the images to review first.
- Picks: A 44, B 48, C 34, D 43. `crack_outside_share` is still the top feature.

Cryo-ET:
- **Object errors are invisible:** merged vesicles 0.52 and a removed vesicle 0.52, even when seen. These are the
  errors Dice also hides (T003). The features do not see them.
- Missed regions 0.71 seen, 0.62 unseen; shifted labels 0.78 -> 0.65; wrong image 0.99 -> 0.81 when held out.
- The score rests on `thickness`, then `precision` and fragment share.

Missing columns (T015): `fibsem_copies.parquet` lacks the 7 image context columns main added in 46a16e0 (`ctx_snr`,
`ctx_sharp`, `ctx_drift`, `ctx_dark`, `ctx_bright`, `ctx_split`, `ctx_saturated`). The model simply does not use
them, and scoring is unaffected (extra columns are ignored). Recommendation: no re-run before the review. These
columns describe exactly what the image-only copies change, so they would make the blur tell easier to learn, not
harder. Decide in the review whether they are wanted at all.

All three: the spectral cross-check disagrees with the trained order (rho -0.27, -0.56, -0.80). It follows the
redundant count features, so it is a weak check here.

## Two deliverables with no task yet
The organisers expect four outputs: an assessment without GT, a ranking of all predictions per tomogram, quality
metrics or maps of likely wrong regions, and a strategy for prioritising expert review. The first two are covered
(T010, T011, T013, then `write_ranking_csv.py` in T021). The last two are not. Two tasks to create at the sync,
owners to be decided. Both keep the same rules as the rest: no GT, no `key.csv`, and **no agreement between
predictions**. Every number comes from one image and one prediction.

### Task A: 3D error maps
- Goal: for each cryo-ET and placenta prediction, a map of where it is likely wrong, in the CONTRACTS.md format
  (`$RESULTS_DIR/<user>/errormaps/<volume>_pred_<id>.tif`, float32, same shape as the prediction, 0 = confident).
- Built from the per-voxel parts of the 3D features: cryo-ET wall contrast along each vesicle, placenta edge score
  along the mask boundary, fragments and holes (`fragment_map.py`, T009). As in FIB-SEM (`fibsem_errormaps.py`),
  count the checks that flag a voxel rather than weighting them, since their units differ.
- Done when: one map per prediction for both datasets; a damage test showing the maps light up where a copy was
  damaged (T015's copies say where); a figure for the write-up; T021 lists the maps among the hand-in.
- Note: 3D volumes are 537 MB, so write the maps compressed, and one volume at a time.

### Task B: review strategy
- Goal: one ranked list per dataset of what an expert should look at first, and a short written rule for the
  write-up that says why.
- Two levels, without agreement between predictions:
  1. Which image or volume first: those whose best score is low (even the best prediction looks poor), and those
     whose best two predictions score almost the same, so the score cannot choose (105 of 169 FIB-SEM images on the
     stand-in table had their best two within 0.01). The second signal reads the scores of several predictions of the
     same image, but each score was computed on its own: no masks are compared.
  2. Which region within it: the regions flagged by the error maps (FIB-SEM: T011's review list, ranked by area;
     3D: task A), on the prediction that would be picked.
- Done when: `review_<dataset>.csv` for the three datasets (rank, volume, prediction, reason, region and its size);
  the rule written in plain English; a check on copies that damaged regions come out near the top of the list.
- To agree first: whether "best two nearly tied" counts as using other predictions. It compares scores, not labels.

## Questions for the morning
1. Do the T015 copies (with groups, image-only copies, wrong image) remove the leave-one-out gap? If not, do we
   fall back to equal ranks, or to fixed weights per size bin (the draft's fallback)?
2. Depth 2 gives coarse scores and many ties. Should we try depth 3, or more trees, judged on held-out copies only?
3. Is the damage mix right? Real model errors are mostly mild. Are T015's mild levels mild enough?
4. When do we run the key, and which numbers do we write down before we see it? Suggested: accuracy of the picks,
   with its spread over look-alike groups, against chance (25%), agreement (29-36%), equal ranks, and sam's 82% as
   a reference only.
5. sam: is `combine.py`'s interface (`fit`, `score`, `EqualRank`, `ctx_` prefix) fine for T010?
