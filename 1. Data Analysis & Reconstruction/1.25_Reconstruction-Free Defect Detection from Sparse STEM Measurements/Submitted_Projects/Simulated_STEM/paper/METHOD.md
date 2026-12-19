# How to read and verify the sparse STEM comparison

The article asks whether a detector can produce a useful inspection list from a fixed packet of measurements. The study compares an archived direct convolutional network with two independently fitted reconstruction-first networks. This file documents the protocol and the calculations available from the supplied summaries. It cannot recreate the fitted detectors or the original clocks.

## 1. Define the unit of comparison

The EMSeek tungsten diselenide images trace to simulations by Khan et al. and Lee et al., with annotations provided by EMSeek. The paper references give the original sources. In the accompanying repository, see study/ATTRIBUTION.md for the data provenance and notices, study/science/EMSEEK.md for the historical study and study/CNN-METHOD.md for the network protocol.

Use original image IDs as the grouping unit. IDs 1 through 48 were used for fitting, 49 through 65 for checkpoint selection and 66 through 74 for calibration. IDs 75 through 86 had other earlier uses and were excluded. The assessment reused 21 originals, IDs 87 through 107. Image identifiers cannot rule out common simulation ancestry.

For each fraction, hold the sampled positions and observed values fixed across methods. At 20%, each 1,024 by 1,024 field contains 209,715 sampled positions. The repeating interleave shifts two pixels per row, with a separate phase for each 128-row strip and a final count adjustment. Use an unmodified simulated view and an added-noise view at the same addresses. The Gaussian noise added to the second view has one quarter of the native sampled intensity standard deviation. These two views contribute 6,266 appearances of 3,133 annotations.

## 2. Trace the three inputs

Each method standardizes intensities using observed values only. A mask bit records whether a reading exists. Each network receives two planes and scores sites on a grid of 4 by 4 pixel cells.

1. **Direct.** Missing standardized intensities are zero. An observation equal to the measured mean gives the pair (0, 1). An unmeasured position gives (0, 0).
2. **Local filling.** At a missing location, take a weighted average over measured neighbors in a 5 by 5 window. Use the outer product of [1, 4, 6, 4, 1] with itself, normalized over observed weights. With no measured neighbor, use zero in standardized units.
3. **Fourier filling.** Estimate the repeating structure with a training-derived power spectrum and a constrained iterative fit. Smooth the local residuals. Both reconstruction methods restore the original observed values, retain the mask and apply separate detectors.

The networks had a shared architecture and separate fitted parameters. The direct and local runs used 24 epochs. They predicted a score and two coordinate offsets per cell. Keep local score maxima in descending order, up to 150 per view. Keep tied scores together and select the lowest eligible threshold for each method and fraction. Require at least 30 matches and 91.5% precision pooled over the calibration views. Apply the frozen threshold to the assessment fields. A hit requires a one-to-one match within three native pixels. Evaluation targets were 90% precision and 75% recall.

## 3. Check the 20% table without fitting a model

[comparison.csv](comparison.csv) contains the full-precision values. The rows direct, local_marked and marked denote direct, local and Fourier detection respectively. Sum hits and false calls to obtain the length of the candidate lists. Sum hits and misses to obtain target appearances. The following checks use only the Python standard library. Run this block from the paper directory.

~~~python
import csv
from math import isclose

with open("comparison.csv", newline="") as source:
    rows = {r["method"]: r for r in csv.DictReader(source)}

for name, row in rows.items():
    hits, false, misses = (int(row[k]) for k in ("hits", "false", "missed"))
    calls, targets = hits + false, hits + misses
    assert targets == 6266
    assert isclose(hits / calls, float(row["precision"]))
    assert isclose(hits / targets, float(row["recall"]))
    assert isclose(2 * hits / (calls + targets), float(row["f1"]))
    print(name, calls, hits, false, misses)

direct = rows["direct"]
local = rows["local_marked"]
saved = float(local["median_ms"]) - float(direct["median_ms"])
delta = 100 * (float(direct["f1"]) - float(local["f1"]))
print(f"Direct minus local F1 in percentage points: {delta:+.4f}")
print(f"Median saving per field: {saved:.2f} ms ({saved / float(local['median_ms']):.2%})")
~~~

Direct returned 5,657 calls with 5,166 hits and 491 false calls. Local returned 5,665 calls with 5,149 hits and 516 false calls. The F1 difference is +0.3431 percentage points before rounding. Subtracting the displayed four-decimal scores gives a different last digit. The relative reduction in median time was 26.77%. The 19.14 ms difference compares median wall times. Warm measurements on one CPU thread include normalization, gap filling where used, inference and candidate selection. They exclude mask generation, scanning, file I/O, data transfer, label matching and human review. No noise-specific timing or confidence interval on the time difference is available. Direct and local met the separate warm median target of less than 100 ms at 20% sampling. Fourier did not. The position errors refer to each detector's own matches.

## 4. Separate archived estimates from new tests

- [sampling.csv](sampling.csv) compares pooled and noisy-only direct results. The pooled sample includes the noisy observations. At 20%, pooled precision was 91.3%, versus 89.7% on the noisy subset. The 20% fraction is the first passing pooled configuration on this grid. The masks and cutoffs also varied.
- [contrasts.csv](contrasts.csv) reports grouped 95% intervals. The original analysis used 10,000 draws of 21 whole fields, keeping the methods and two views together. The paired interval at 20% includes zero and lies inside the chosen one-point tolerance. Summary counts alone cannot regenerate these intervals.
- [transfer.csv](transfer.csv) counts field-wide detections and intact-field alerts in a separate camera simulation. [sites.csv](sites.csv) concerns another task where the detector has 64 candidate positions and can inspect one. After local calibration, direct recall was 0.20 percentage points below the strongest control, completion. The interval from −1.27 to +0.78 percentage points compares direct recall against the highest recall among five controls in each of 10,000 paired resamples. This requires the original paired field outcomes. The second task cannot validate field-wide detection.
- From the accompanying repository root, run `python3 -IBS check_results.py` to check all three archived pipelines. The notebook study/Study.ipynb checks the direct and local grid and displays the saved Fourier result. The executable demonstration uses a physical lattice reader. Field-wide CNN fitting code, inference code and trained weights are absent. There is no basis for inferring an experimental frame rate, dose reduction or real-material accuracy. Testing selective refinement during a scan remains a proposal.
