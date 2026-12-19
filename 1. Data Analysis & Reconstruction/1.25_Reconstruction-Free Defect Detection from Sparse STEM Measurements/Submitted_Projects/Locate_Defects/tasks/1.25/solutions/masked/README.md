# WSe₂ sparse detection, round 125

At 25% sampling, providing the spatial sampling mask improved held-out F1 from 0.84505 to 0.87192. The paired improvement was 0.02687, with a 95% frame bootstrap interval of 0.02361 to 0.02996. Both models used the same reconstruction. A fixed lattice detector reached 0.48089.

This is a local comparison on the staged images. The historical 0.415 to 0.407 result lacks a verified matching split, scorer and masks here. Only the within-round difference isolates the effect of spatial mask information. The stretch goal of 0.9415 was missed at 25%.

## Held-out evaluation

F1 pools counts over all detections. Precision measures the fraction of detections that match, recall the fraction of labels found. Error is mean Euclidean distance among matched pairs. Runtime is median / 90th percentile milliseconds for one 1024 × 1024 image on the shared RTX A6000.

| Sampled | Detector | F1 | Precision | Recall | Error px | ms |
|---|---|---:|---:|---:|---:|---:|
| 25% | Classical | .4809 | .4796 | .4822 | .834 | 5.35 / 8.19 |
| 25% | Reconstruction | .8450 | .8598 | .8308 | .497 | 15.72 / 19.24 |
| 25% | Mask-aware | .8719 | .8794 | .8646 | .488 | 15.66 / 18.27 |
| 10% | Classical | .2153 | .1742 | .2818 | .999 | 5.29 / 8.34 |
| 10% | Reconstruction | .5056 | .5593 | .4613 | .599 | 15.18 / 18.23 |
| 10% | Mask-aware | .5985 | .6284 | .5712 | .574 | 14.74 / 17.71 |
| 50% | Classical | .7299 | .7440 | .7163 | .783 | 5.25 / 8.10 |
| 50% | Reconstruction | .9595 | .9481 | .9711 | .465 | 15.37 / 16.99 |
| 50% | Mask-aware | .9650 | .9541 | .9761 | .452 | 15.67 / 17.84 |

Wall time starts with a sparse canvas and mask in host memory. It includes host to device transfer, normalization, interpolation, inference, peak suppression, thresholding and synchronized coordinate return. It excludes mask generation, acquisition, canvas preparation, file I/O, model loading and scoring. Five warm-ups per method, rotating method order, 60 calls per row. Runtime differences between U-Nets are small relative to variation.

## Coverage and leakage checks

- All 107 image SHA-256 values passed against the parent manifest. Rechecked 214 files on Slavica with locally computed label digests. All images were grayscale uint8 1024 × 1024, each paired by numeric stem with a normalized YOLO text file. All 16,030 centers were unique within their frame and in bounds. Average center contrast per frame after Gaussian bandpass filtering was 0.371 to 0.540 standard deviations, above the maximum axis-swapped control of 0.250. This checks orientation and alignment statistically.
- Train frames 1 to 63 contain 9,462 labels. Validation frames 69 to 82 contain 2,089. Held-out frames 88 to 107 contain 3,000. Ten intervening frames with 1,479 labels were excluded. No patches of one frame crossed splits. Pre-split checks examined hashes, alignment and repetition only.
- No exact pixel or label-file duplicates. All 5,671 pairs were checked. Repeating lattice structure yields high raw correlation, but peak phase-only correlation after 4× binning was at most 0.10645. A binned translation estimate within ±250 px followed by median refinement gave at most 17 nearby label centers per pair, versus at least 124 labels per frame. See audit.py, groups.py and similarity.py. These checks can miss rotated, distorted or partially overlapping sequences. No acquisition, specimen or sequence IDs were supplied. Frame IDs are proxies, so cross-specimen independence is unverified.
- Per-frame random permutations independent of intensities and labels gave nested masks with 104,858 / 262,144 / 524,288 observed pixels. Validation used seed 0. Test used seeds 1, 2 and 3. All 180 masks were shared by the three methods. Unique targets count once per seed, giving 9,000 label opportunities per table row. Mask digests, counts, timings and distances are in cases.json.
- No full-image normalization. Gaussian normalized convolution with sigma 1.35 px uses measured samples alone, leaving their standardized values untouched. Replacing all hidden values by NaN left all detector outputs unchanged in check.py. Labels enter the supervised loss, validation, integrity checks and scoring only.
- Both 386,353-parameter U-Nets used the same initialization, 4,500 updates, batches of 16 random 128-square crops, AdamW schedule, weighted heatmap loss and seeded Bernoulli masks, with half the batch at 25%. Channel two holds the observed fraction everywhere for reconstruction-first and the binary mask for mask-aware. The classical score compares a dim center with neighboring lattice sites, bright columns and voids using offsets estimated on training frame 1. It assumes the same lattice orientation and scale.
- Validation selected step 4,500 for each network from 1,500 / 3,000 / 4,500 by 25% F1. Peak thresholds maximized validation F1 separately by method and rate. The lock binds source, manifests, weights and thresholds before test scoring. No test tuning. One training seed. The 10,000 paired frame resamples keep masks together and cannot resolve training variation or dependence between frames.
- Match one prediction to one annotation at most, within an inclusive 4 px radius. A 17 × 17 maximum filter separates predictions by more than 8 px, checked on every case. The disjoint match disks allow nearest-label scoring. Independent minimum-cost assignment reproduced all 540 cases on the mini. A third check used augmenting paths for the primary score with Hillclimb. Its zero spread measures deterministic replay only.

## Failures

At 25% the aware model had 7,781 true positives, 1,067 false alarms and 1,219 misses. Reconstruction-first had 7,477 true positives, 1,219 false alarms and 1,523 misses. The aware model won on 57 of 60 paired masks and 20 of 20 frames after pooling repeats.

- Frame 107 seed 1 had the lowest aware F1, 0.8108 versus 0.8123. It had 30 false alarms including (374.5, 2.5), and 19 misses including (608.5, 1012.5).
- Frame 93 seed 3 had the largest regression, 0.8742 versus 0.8845. There were 15 false alarms and 23 misses. The coordinate replay exports failures.json for all 60 primary cases.
- A descriptive check of 5 × 5 windows around labels found 916 with at most three measured pixels. Recall in these windows was 0.715 aware versus 0.743 reconstruction-first. With four to six it was 0.851 versus 0.823, and with seven or more it was 0.914 versus 0.859. This is post-evaluation analysis only. See coverage.json.

## Reproduction

Both networks interpolate missing pixels. This experiment isolates the value of the mask **after reconstruction**. A direct detector must bypass that operation.

[Scores](evidence/summary.json) · [Paired uncertainty](evidence/paired.json) · [Coverage](evidence/coverage.json) · [Frozen settings](evidence/lock.json)

Run in a fresh copy with Python 3.12, PyTorch 2.12.1, NumPy 2.5.1, SciPy 1.18.1 and Pillow 13.0.0. Put the EMSeek grayscale PNGs in `image/` and matching normalized text annotations in `bbox/`. The training run used one RTX A6000. The original images, weights and coordinate archive stay outside Git.

```sh
shasum -a 256 -c images.sha256
shasum -a 256 -c bbox.sha256
python3 check.py
python3 train.py 4500
python3 evaluate.py validate
python3 evaluate.py test
python3 replay.py .
python3 failure_analysis.py
```

After evaluation, open [comparison.ipynb](comparison.ipynb) in the same directory. To use the recorded run instead, open the notebook in the extracted `wse125.zip` from the mini. The notebook reads saved coordinates and requires only NumPy and SciPy. For inference load `Detector("aware", device="cpu")` from infer.py with the matching lock.json and checkpoint in the same folder.
