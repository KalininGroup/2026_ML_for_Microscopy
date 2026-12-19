# Draft: combining the features (max, 2026-12-16 evening, for the morning sync)

Context for sam and his sessions. This is a proposal, not a decision. Each of us keeps their own part.

## The rule it has to keep
A score is computed from one image and one prediction, without the ground truth (GT) and without the other
predictions (tasks/PLAN.md). Weights never come from the GT. The FIB-SEM part is scored on a hidden set of 169
images, so whatever we build has to run as a script on unlabeled images. `key.csv` and `evaluate.py` are a last
check, run once, and nothing is tuned after it.

## The idea
One pool of features for every dataset. Each feature is weighted by how useful it is on the data it is applied to,
and some fall to 0 (FIB-SEM band order means nothing on cryo-ET). The weights are allowed to vary from one
prediction to the next: texture can matter for small objects and not for large ones. Features can also act
together.

## Proposed design, in three layers
1. **Quality features.** Higher means better. They return NaN where they do not apply (band order outside FIB-SEM).
   This is what exists today: `cryoet_wall.FEATURES`, `placenta_image.FEATURES`, and the FIB-SEM checks in T011.
2. **Context variables.** These describe the case but are not quality: object size, foreground fraction, image
   contrast, lamella thickness, dataset. They decide which quality features matter. They are never scored for
   themselves.
3. **A combiner trained on damaged copies, not on the GT.** Take every prediction we have and make damaged copies of
   it (the damage test we already run: grow, shrink, remove, blob, speckle, swap a class, at a mild and a strong
   level). Then train a classifier to tell an original from a damaged copy, from the quality features plus the
   context variables. The score is the classifier's probability of "original".
   - Gradient-boosted trees (scikit-learn `HistGradientBoostingClassifier`, already a dependency) give weights that
     vary with the context and capture interactions between features without us listing them.
   - `monotonic_cst=+1` on every quality feature: better on a feature can never lower the score. The context
     variables have no constraint. `interaction_cst` can limit which features may combine, if we want it readable.
   - The trees stay shallow (depth 2-3, few leaves). A deep model learns the traces our damage functions leave behind,
     not the quality of the mask.
   - A feature that does not respond to damage on a dataset gets no splits there, so its weight is about 0.

## Copies the combiner learns from (not only damaged labels)
Each copy is one image and one label, with a target that says whether the pair should score as good (1) or bad (0).
| copy_kind | what changes | target | what it teaches |
|---|---|---|---|
| `original` | nothing | 1 | |
| `image_nuisance` | the image only: noise, blur, contrast or gamma, slow intensity drift; the label stays right | 1 | ignore changes that are not errors (features that jump here lose weight) |
| `label_damage` | the label: grow, shrink, remove, blob, speckle, class swap, merge; mild and strong | 0 | catch real kinds of error |
| `misregistration` | the label shifted or rotated by a few pixels against the image | 0 | the label has to sit on the image's edges |
| `wrong_image` | a well-formed label put on another image of the same dataset (FIB-SEM: from another look-alike group, never a repeat exposure of the same lamella) | 0 | shape alone is not enough: this makes image-based features count |

`image_nuisance` copies are what stop the combiner from scoring "anything that changed" as bad. `wrong_image` is
the strongest guard against learning the traces our damage functions leave, because nothing in that label was
damaged.

A second way to get weights, with no copies at all, is to estimate how reliable each feature is from how the features
agree with one another across predictions (unsupervised ensemble, for example a spectral meta-learner). This compares
features, not predictions, so it is not consensus. It is worth a try in T013 as a cross-check of the trained weights.

## The table T015 writes and T013 reads
`$RESULTS_DIR/max/training/<dataset>_copies.parquet`, one row per copy:
- id columns: `dataset`, `volume` (FIB-SEM: image_id), `group` (unit for held-out folds: volume, or lamella look-alike
  group), `pred_id` (FIB-SEM: slot), `copy_id`, `copy_kind`, `damage`, `level`, `target`;
- context columns: names start with `ctx_`;
- every other column is a quality feature: higher is better, NaN where it does not apply.

## Overfitting
Adding interactions adds capacity, so it does not reduce overfitting. What limits overfitting is the number of
independent units, not the number of rows: about 36 look-alike groups in FIB-SEM, a handful of cryo-ET and placenta
volumes. Copies multiply the rows but not the information. So: shallow trees, monotone constraints, folds held out by
`group`, and every copy of a prediction stays in the same fold as that prediction.

## Fit once and freeze
Train on all our unlabeled predictions (all datasets, no key), then freeze the model. A frozen model still scores
one image and one prediction (`score(image, label) -> float` in CONTRACTS.md) and runs unchanged on the hidden
FIB-SEM set. Refitting on each test set would also be GT-free, but it would make a score depend on the other
predictions.

## Checks before we trust it (T013 and T015)
- **Leave one kind out.** Train without, for example, speckle (or without all `wrong_image` copies), and test on it. If the score only catches
  damage types it has seen, it learned our damage functions, not quality.
- **Hold out by group.** Hold out whole volumes, or for FIB-SEM a whole lamella with its look-alike images, so that
  no near-copy of a test case was seen in training.
- **Damage strength.** The mix of damages is the hidden prior of this method. Real model errors are mostly mild, so
  the mix should be mostly mild damages.
- **Feature effects.** Show how each feature moves the score, for example with partial dependence plots, so that the
  "texture matters for small objects" effect is visible and can be explained in the write-up.
- **The key, once.** Run it on FIB-SEM at the end and report the result as it comes out.

## Fallback
Your equal-weight geometric mean (`geomean`) stays the safety net. A step between the two would be damage-test
weights per size bin (fixed weights within each bin), with no trained model.

## Practical points
- FIB-SEM feature table is ready: `hack.features.fibsem_features.features(image, label, pixel_nm)` and
  `scripts/fibsem_features.py` (676 labels, 66 quality features, 30 `ctx_` columns, 2.6 min) on max/T011-fibsem-rules.
- The damage functions now live in two places: `scripts/placenta_damage_test.py::damage(mask, kind, level, rng)`
  (binary 3D) and `src/hack/features/fibsem_damage.py` (2D, several classes, on branch max/T011). A shared
  interface, `damage(label, kind, level, rng)`, in `src/hack/common/` would let one combiner train on all datasets.
- The combiner itself would go in `src/hack/common/combine.py`, used by T010 (3D) and T013 (FIB-SEM). Whoever starts
  first writes it, after we agree on it in the morning.
- Feature tables: one row per prediction with `dataset, volume, pred_id`, then the quality columns (NaN if they do
  not apply), then the context columns. We should agree on a naming rule for the columns so that the combiner can
  tell quality from context, for example a `ctx_` prefix.

## Open questions
1. One combiner for all datasets, with `dataset` as a context variable, or one per dataset? One for all shares what
   is learned across datasets; one per dataset is simpler to check.
2. Do you agree that fitting on the other predictions and then freezing is not "combining predictions"? No masks are
   ever merged.
3. Which damages count as realistic for cryo-ET and placenta, and in what mix?
