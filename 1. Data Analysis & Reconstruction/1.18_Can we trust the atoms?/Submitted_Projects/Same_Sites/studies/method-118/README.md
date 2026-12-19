# A label-free cutoff rule, tested on images never scored before

Rohitdutt Pujari · challenge 1.18 · [Protocol](PROTOCOL.md), hashed before any detector ran on the new images

**The rule beats the starter as shipped, by the criterion set in advance.** On 10,000 procedural images that no earlier study had scored, it measured 397,160 of 453,828 reference spacings against 391,395 for the starter. That is 1.27 points more (95% interval 1.22 to 1.32). Pooled F1 rose from 0.9567 to 0.9595 and the spacing error on shared spacings did not change. The gain is small, and it costs extra detections: 6,416 against 3,415.

## The rule

The starter scales the raw image and then filters it, so its 0.25 cutoff stays on the unfiltered scale. Filtering first gives the starter's detections at an equivalent cutoff `t_eq` that the image alone determines ([rule-118](../rule-118/README.md), [equivalence-118](../equivalence-118/README.md)).

The rule runs the starter's own smoothing pipeline at the cutoff `min(0.25, t_eq)`. It has no free parameter, nothing is fitted and it needs no labels.

```python
lo, hi = np.percentile(img, [1, 99])
lo2, hi2 = np.percentile(gaussian_filter(img, 1.0), [1, 99])
t_eq = (lo2 + 0.25 * (hi2 - lo2) - lo) / (hi - lo)
cutoff = min(0.25, t_eq)
```

## The registered test

The images are the 10,000 procedural scenes of `dataset.pkl` in the [ParticleLocSeg record](https://doi.org/10.5281/zenodo.10887716). Column positions are known. No image was left out: none repeats a scene of the ladder set, and all have at least two columns. The ladder scenes come from another file of the record. A check made after scoring, with a tolerance of 0.05 px in place of exact equality, also found no new image whose columns match any of the 510 scenes used before. The image is the unit, and intervals come from 10,000 resamples of images.

| Arm | Measurable spacings | Share | Precision | Recall | F1 | Missing | Extra | Spacing error, px |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Raw | 408,664 | 90.0% | 0.846 | 0.947 | 0.894 | 33,580 | 110,037 | 0.419 |
| Starter, as shipped | 391,395 | 86.2% | 0.994 | 0.922 | 0.957 | 49,962 | 3,415 | 0.263 |
| Filtered first | 397,157 | 87.5% | 0.989 | 0.931 | 0.960 | 43,785 | 6,397 | 0.266 |
| Fixed cutoff 0.15, tuned with labels | 402,925 | 88.8% | 0.944 | 0.941 | 0.943 | 37,493 | 35,753 | 0.270 |
| **Rule** | **397,160** | **87.5%** | 0.989 | 0.931 | **0.960** | 43,782 | 6,416 | 0.266 |

453,828 reference spacings. The spacing error of each arm is over its own measurable spacings.

| Criterion, rule minus starter | Result | Met |
|---|---|---|
| Measurable spacings up by at least 1.0 point, lower limit above zero | +1.27 points (1.22 to 1.32) | Yes |
| Lower limit of the F1 difference at least −0.002 | +0.0029 (0.0025 to 0.0032) | Yes |
| Upper limit of the error difference on shared spacings at most 0.02 px | 0.000 px | Yes |

The third criterion is met trivially. Lowering the cutoff only adds peaks, so every spacing the starter measures is measured by the rule from the same two detections.

## What the comparison arms show

**A cutoff tuned with labels did not travel.** The fixed cutoff with the best F1 on the development images was 0.15. On the new images it measured more spacings than the rule (88.8% against 87.5%) but admitted 35,753 extra detections, and its F1 fell to 0.943, below the starter. The rule was set from each image and held its precision.

**The rule is filtering first, wherever `t_eq` is below 0.25.** That was the case in 9,961 of the 10,000 images (median `t_eq` 0.222, 5th to 95th percentile 0.207 to 0.234). The rule and filtering first differ by a net three measurable spacings. The rule adds one thing: it never raises the cutoff above 0.25.

**Raw detection measures the most spacings and is not usable.** It has 110,037 extra detections and a spacing error of 0.419 px.

Ordered by the mean `Noise_Value` of each image's table, the gain is 1.39, 1.38 and 1.04 points in the lowest, middle and highest third. The direction of that column was not checked, so the thirds are not labelled as more or less noisy.

## Cohorts scored before

These had been scored by earlier studies, so they are not part of the test. The experimental rows are agreement with fitted references.

| Cohort | Starter | Rule | Extra, starter | Extra, rule | Note |
|---|---:|---:|---:|---:|---|
| Ten experimental frames, 514 spacings | 455 | 474 | 51 | 51 | `t_eq` below 0.25 in all ten |
| Development images, 49,824 spacings | 43,998 | 44,597 | 716 | 1,130 | |
| Wei, 94 images, 27,804 spacings | 17,947 | 17,948 | 38,627 | 38,628 | `t_eq` is above 0.25 in 86 of 94 images, where the rule is the starter |

On the ten frames the fixed cutoff of 0.15 measures 499 spacings with 54 extra detections, more than the rule. On Wei it adds 1,150 extra detections for 137 more spacings.

## Limits

- The gain is 1.27 points. The rule narrows the loss and does not remove it: the starter measures 86.2% of the reference spacings here, the rule 87.5% and raw detection 90.0%.
- Extra detections nearly double, from 3,415 to 6,416 in 10,000 images. Precision falls from 0.994 to 0.989.
- The new images come from the same generator as the ladder set. They are procedural images, not multislice simulations and not experiments. The margin of 1.0 point was chosen knowing that filtering first had gained 1.45 points on the ladder set.
- On experimental data the rule has only been scored on cohorts used before, and only as agreement with fitted references. On the Wei images and on the two repeated-scan series the equivalent cutoff is mostly above 0.25, so the rule changes nothing there.
- The rule is the cutoff effect turned into a setting. It does not address spacings lost for other reasons, which is most of the loss on synthetic images ([rule-118](../rule-118/README.md)).
- The images were written by the authors of ParticleLocSeg to train their network. The starter finder is not trained, so this does not leak.
- A protocol lock is my own record of the order of work. It cannot be checked independently from this repository. After scoring, one line of `common.py` was changed, the default folder for the image array. `protocol.lock.json` records the earlier hash under `relock`, and no result changed.
- The 1.3 GB array of images is not in the repository. `verify.py` rebuilds the table and the verdict from the saved detections and reference coordinates. It cannot repeat the detections on the new images without the source file.

## Reproduce

Offline, NumPy and SciPy, about half a minute:

```
python -E -B verify.py
```

From the source file (needs pandas for the starter's pinned loader, and several GB of memory). The scripts read the images from the folder named by `METHOD118`, or from `data/` here.

```
python -I -B prepare.py <path to dataset.pkl>
python -E -B pilot.py
python -E -B detect.py
python -E -B score.py
python -E -B score.py experimental
python -E -B score.py dev
python -E -B score.py wei
```

Reference coordinates and the index are derived from the ParticleLocSeg record, CC BY 4.0.
