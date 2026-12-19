# The archived benchmark

Rohitdutt Pujari · challenge 1.18 · [Front page](../README.md) · [Study index](../studies/README.md)

The sections below are the baseline evaluation as written. Three of its numbers are qualified above: the 32 lost pairs are partly a cutoff effect, the coverage loss depends on the fixed cutoff, and the 9.77 pm figure is for a static crystal.

![On frame 4, called frame 03 in the viewer, the smoothed detector scores 0.899 F1. Six lost endpoint matches, circled in teal, affect seven gold spacings.](overview.png)

[Inspect frame 4](../studies/benchmark/Inspect.html) · [Executed notebook](../studies/benchmark/evidence/atoms/Same%20Sites.ipynb)

On ten experimental STEM images, Gaussian smoothing reduced the mean absolute spacing difference from the fitted references from **0.374 to 0.222 pixels** for the 450 pairs measurable both ways. All ten smoothed images passed the detection test, yet **32 of the original 482 pairs** lost a matched endpoint. Reviewing 32 of 733 raw peaks caught all 28 lost reference sites.

We also trained a model to predict a 90% error radius for displacement measurements. On a separate 500-frame SrTiO₃ acquisition it covered 69.8% of linked measurements.

### What changed after smoothing?

The same peak finder reads each raw image and its Gaussian-smoothed copy (σ = 1 pixel). We match detections to reference sites within two pixels. Each reference site connects to its nearest neighbour, counting a shared pair once. A spacing survives when both reference endpoints still have matches.

Of 514 annotated pairs, 482 were measurable on raw images and 455 after smoothing. The second count includes **five newly measurable pairs**. Subtracting the totals hides those gains and understates the 32 losses. The mean differences above use exactly the same 450 pairs and measure agreement with fitted references, not absolute accuracy. Experimental annotations are approximate.

[Per-frame counts](../studies/benchmark/evidence/atoms/results/experimental/frames.csv) · [Differences for each pair](../studies/benchmark/evidence/atoms/results/experimental/pairs.csv) · [Aggregate measurements](../studies/benchmark/evidence/atoms/results/experimental/measurement.csv)

### Which measurements need review?

Flag a raw peak if the smoothed image has no detection within four pixels. Two valid matches to one reference site can be at most four pixels apart. A nearby peak can still be the wrong one.

On the ten frames, reviewing **32 of 733** raw peaks caught all 28 lost reference sites. Four warnings lacked a raw reference match. Ranking by low confidence caught 19 lost sites at the same workload. Two simpler distance rules tied our result. On synthetic data the rule missed 757 of 12,111 lost sites. [Warning counts](../studies/benchmark/checks/flag_summary.csv)

For whole-image selection, a simple count comparison retained 3,599 passing synthetic images at 75% coverage. Spatial agreement retained 3,597 and starter confidence retained 3,521. [Coverage plot](../studies/benchmark/evidence/atoms/figures/Review.png) · [How Valency MCP prompted the count comparison](Valency.md)

### Detection and localization at full coverage

| Evaluation set | Readout | F1 | Missed sites | Extra detections | Mean matched position difference from reference (px) |
|---|---|---:|---:|---:|---:|
| 4,848 synthetic variants, 404 scenes | Raw | 0.829 | 22,334 | 91,441 | 0.738 |
| Same synthetic images | Smoothed | 0.956 | 22,454 | 2,995 | 0.461 |
| 10 experimental images | Raw | 0.944 | 25 | 56 | 0.410 |
| Same experimental images | Smoothed | 0.927 | 51 | 51 | 0.261 |

These are pooled detection scores. Each image passes separately at F1 ≥ 0.80. All variants of each synthetic scene stay together across splits. The position differences here pool every matched site for each readout. For the synthetic set the reference is the known coordinate. For the experimental frames it is a fitted position. The spacing differences at the top of the page are for nearest-neighbour distances on the 450 shared pairs.

| Data | Coordinates and confidence | Reliability versus coverage |
|---|---|---|
| Synthetic | [Compressed predictions](../studies/benchmark/evidence/atoms/results/ladder/predictions.csv.gz) | [Coverage table](../studies/benchmark/evidence/atoms/results/ladder/coverage.csv) |
| Experimental | [Predictions](../studies/benchmark/evidence/atoms/results/experimental/predictions.csv) | [Coverage table](../studies/benchmark/evidence/atoms/results/experimental/coverage.csv) |

### Does the error radius transfer?

For a five-site displacement, the centre column minus the mean of its four corners, a model predicts a radius meant to contain the error 90% of the time.

| Test on SrTiO₃ | Coverage against reference A | Against reference B |
|---|---:|---:|
| First stack, proposed radius | 61.7% | 62.3% |
| Separate 500-frame acquisition, proposed radius | 69.8% | 70.4% |
| Same acquisition, radius multiplied by 1.59, a factor fitted on the first stack | 94.0% | 94.2% |

The rescaled radius averaged 25.58 pm. A constant radius of 14.45 pm covered 73.6% against reference A.

On the 500-frame test, only three of 20 blocks passed our reference-quality check. The references are fits to frame averages from the same acquisition, so they are repeat measurements and not true positions. SrTiO₃ nominally has no displacement of this kind, so the test cannot show how the radius behaves on a displaced specimen.

Use the map to prioritize review. A low estimated error cannot certify a measurement in picometres.

[Acquisition check](../studies/acquisition-check/README.md) · [Reference sensitivity](../studies/reference-swap/README.md) · [Wei transfer and exclusions](../studies/identity/Report.md) · [Cell displacement](../studies/cells/README.md) · [Confidence map](../studies/uncertainty/Map.html)

### When one atom moves, does its image move as far?

In a simulated SrTiO₃ crystal, we displaced Ti by ±10 pm. The U-Net measured a change of **9.77 pm** over the imposed 20 pm difference. When the oxygen in that projected column moved with Ti, the measured change was **20.09 pm**. A Gaussian fit gave a similar contrast. The noise-free fit recovered 41%, 50% and 63% of the Ti-only motion at 5, 10 and 20 pm. The fraction depends on shift size. This tests the response of the simulated image and readout together. It cannot certify experimental positions.

[Change the optics, sampling and noise](../studies/shift-study/Compare.html) · [Signed displacement study](../studies/shift-study/README.md) · [Comparison with Datta et al.](../studies/shift-study/Datta%20comparison.md)

![Response to moving titanium and the projected column in static lattice simulations.](../studies/shift-study/response.svg)

### What this does not show

- Physical accuracy in picometres. The experimental references are annotations or fits to images. Only the simulations prescribe the motion.
- How the radius behaves on a specimen with real displacement, or on a second independent acquisition.
- That smoothing helps in general. We tested one filter width on ten experimental images.
- That the review flag is better than simpler rules. Two distance rules tied it, and on synthetic data it missed 757 of 12,111 lost sites.
- That the pretrained detector had never seen a similar specimen. The base-scene split cannot prove it.

### Check it yourself

Download [Inspect.html](../studies/benchmark/Inspect.html) with GitHub’s **Download raw file** button and open it locally. The main example works offline. On frame 4 (the viewer calls it frame 03), look at the warnings before revealing the reference sites. Six lost matches affect seven of 47 original spacings. On frame 7 (frame 06 in the viewer) all 47 survive.

Run this from the repository root with Python 3.12. It uses the standard library, checks the archived results in a temporary copy and takes about 20 seconds.

```sh
python -I -B check.py
```

In a repository checkout use this command, not `studies/benchmark/verify.py`. That script expects the unzipped package, where `predictions.csv` is stored uncompressed. The repository keeps only `predictions.csv.gz`, and `check.py` unpacks it into the temporary copy and confirms its hash before running the same checks.

Expect seven losses on frame 4, which the script prints as frame 03, and 32 across the ten frames. [Repeat inference and scoring](Reproduce.md) · [Data preparation](../studies/benchmark/evidence/atoms/README.md)
