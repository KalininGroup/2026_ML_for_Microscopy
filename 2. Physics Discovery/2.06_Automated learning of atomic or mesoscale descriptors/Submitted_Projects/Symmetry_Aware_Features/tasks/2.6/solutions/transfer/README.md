# Task 2.6 | Ising image descriptors

Run in this directory with a fresh absolute output path. The full panel runs serially on one CPU. It generates its own inputs and writes the precharge ledger, spin arrays, predictions, confusion matrices, failures and timing under the output directory. No network, downloads, accelerator or external data needed. The measured stack was Linux, Python 3.12.13, NumPy 2.5.1, SciPy 1.18.0, scikit-learn 1.9.0. Use the same versions for exact simulation and solver comparisons.

```sh
UV_OFFLINE=1 PIP_NO_INDEX=1 nice -n 15 python3 -B replay.py A /absolute/new/output-A radial_original radial_mid learned_original learned_mid physics_logit learned_linear radial_linear radial_original radial_original
```

For B use `python3 -B replay.py B /absolute/new/output-B`. The two last radial repetitions in A are omitted by default. For the directional stress test only use `python3 -B replay.py A /absolute/new/output-test test`. C is reserved exclusively for independent review. Budget each fit series separately before launching. Use an even 32 × 32 grid for the provided simulator.

## Encoder only

The frozen encoder requires only NumPy. Its input is a batch of binary images, with values −1 or +1. It expects training labels as integer regime IDs. Use several independent training examples per class. No temperature, interaction, transformation or other metadata is passed. Keep the fitted encoder fixed between training and prediction.

```python
from learned import Multiscale
encoder = Multiscale().fit(train_images, train_labels)
train_vectors = encoder.transform(train_images)
test_vectors = encoder.transform(test_images)
```

Each row has six coordinates. The model regresses the center pixel on eight neighbors separately by class. A gap in mean absolute weights partitions those neighbors into two groups. Let a and b be their respective local averages and aa the first group's filter applied again to a. Features are spatial means of a·x, b·x, a², a⁴, aa² and aa·a. The model learns the split. Locality, periodic boundaries, pooling, the gap heuristic and the moments are supplied. Translation and global sign invariance follow from these choices. Rotation and reflection invariance follow if the selected sets are closed under those operations. The synthetic rows in check.py intentionally violate that condition.

## Readout and benchmark

```python
from encoder import fit
encoder, rule, _ = fit("learned_mid", train_images, train_labels)
predicted_ids = rule.predict(encoder.transform(test_images))
```

The benchmark uses fixed names. The local discriminant assumes nondegenerate training groups and ordered class means, as in the supplied simulation. For arbitrary textures use the encoder alone with a suitable classifier.

| Prefix | Mapping |
|---|---|
| learned | Six supervised multiscale moments from learned.py, frozen from the earlier focus run |
| radial | Twelve log radial power bins, standardized then projected to four principal components, first oriented by lowest frequency loading |
| physics | Absolute magnetization and two neighbor energies |

| Suffix | Boundary |
|---|---|
| original | Earlier Local readout, 15% into a wide training gap from the smaller first-coordinate end |
| mid | Same rule with the threshold at 50% |
| linear | Always use the regularized covariance discriminant used on narrow gaps |
| logit | Standardized logistic regression for the textbook baseline |

A wide gap means the distance between adjacent class ranges on coordinate one exceeds one quarter of their mean separation. The original and midpoint rules use only coordinate one there. All three ordered rules use the same fitted linear plane for each narrow gap. The radial_original arm is the prior radiallocal control. Every mapping and rule fits only on the training indices. The learned split uses class labels, while radial projection uses no labels.

Within each of ten independent seeds per group, simulate 60 images per regime for 140 sweeps using original.py from snapshot 9f4ab29. Four-class ordinary validation uses stratified five-fold splits shuffled with seed 42. Labels 0, 1, 2 denote T = 1.6, 2.27, 3.5 at J₂ = 0. Label 3 denotes T = 2 at J₂ = −0.5. Transfer retrains on all 180 zero-interaction images. The same fit predicts those first three temperatures at J₂ = −0.10 and +0.10. No adaptation to test data. These are finite simulations without a check for equilibrium.

Each method JSON has calls indexed by seed and condition. Index i in the original call string has true label floor(i/60) within that condition. Subsequent strings give quarter, half and three-quarter turns, horizontal reflection and its three rotations, shifted quarter turn and shifted original, using periodic shift (7,11). The nine extra views are dependent checks. Only the original counts toward accuracy. Shift score is the sum of errors on both signs. Timing includes mapping all prepared views, excluding their construction. Drift is maximum absolute feature change with count above 1e-8. Failure indices are zero-based within condition. Confusion rows are true classes. Columns are predictions.

The evidence directory contains compact saved case results, including the predicted labels for every view. The complete numerical diagnostics and fit records are also retained in the task's A and B directories. The local fixed scorer is separate from the encoders. There is no official score or hidden test result.

## Audit without running models

From the package root, run `python3 -B evidence/readback.py` with the Python standard library. This verifies package hashes and reconstructs confusion matrices, per-seed errors, failed examples and view changes for each saved run. To recount a new replay, pass one or more method JSON paths as arguments. Run with assertions enabled. Machine-specific ledgers remain on the run host. The independent panel C counts are in review.json.
