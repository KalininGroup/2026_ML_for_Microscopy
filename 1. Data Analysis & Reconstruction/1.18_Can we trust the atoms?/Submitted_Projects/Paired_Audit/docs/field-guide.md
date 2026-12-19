# Review one field without labels

Start with the included field. The reader opens the `image` array only. Its predictions never use the supplied reference array.

```bash
python -m tools.measure
python -m tools.measure my_field.npy --out reproduction/my-field
```

A new file must be a finite two-dimensional real numeric array stored with NumPy as `.npy`, or as `.npz` under the key `image`. A stack needs a scientifically justified slice selection outside the program. Supply intensities in their original order, with rows along y and columns along x. Objects, RGB arrays, missing data and empty images are rejected. The detector was evaluated on bright peaks.

### Use the outputs together

|File|Question|
|---|---|
|`starter.csv`|Where are the peaks in the raw image?|
|`gaussian.csv`|What did the same localizer find after σ = 1 px Gaussian smoothing?|
|`patch.csv`, `pixelflow.csv`|How would the two frozen readouts rank the raw detections?|
|`changes.csv`|Which detections align within 2 px, and which only appear on one side?|
|`window_check.csv`|Which smaller local peaks did the raw 9 × 9 maximum test suppress?|
|`measurement.json`|How many alignments were possible, and how far did their coordinates move?|

For the included field 00000, the detector emits 70 candidates on the original and 65 after smoothing. The two sets have 65 one-to-one alignments, leaving five raw-only candidates. Those five are defined *between prediction sets*. The paired reference audit asks a different question. Against 66 approximate reference positions, the two runs have 65 and 61 true positives, respectively. Neither alignment implies that a candidate was physically correct.

1. Inspect both fields at the same scale before interpreting a change. Is there a contiguous region where detections disappear?
2. Use the change table and point scores to choose where to look. A low score can be a false alert. A high score gives no assurance that adjacent missing columns were found.
3. Examine the original signal at any apparent gap. Check pixel calibration, orientation, contrast and whether the detector's spatial window could span several local maxima.
4. An unlabelled field cannot supply F1 or a localization error. The program reports displacement between detections. Estimating reliability on a new instrument would require new, independently annotated fields.

The tool is designed for review. It does not control an instrument, classify a specimen, infer a vacancy or issue a pass/fail decision for an unlabelled sample.

### Look for missing regions without labels

The optional **3×3 only** layer in [review.html](../review.html) uses the same calculation as `window_check.csv`. It marks raw, integer pixel sites with a strictly higher neighbor inside the larger window. To qualify, a site must be a local maximum in 3 × 3, have positive local prominence above 10⁻⁸ and exceed the starter’s normalized height of 0.25. It must fall below the maximum in 9 × 9. The computation uses the original intensities before display scaling and does not consult the labels. The markers are excluded from all official predictions, learned scores, F1 values and adoption decisions.

Try this on scene 170, view 00. Turn off **Reference** and **Missed**, leave **Match** on, then turn on **3×3 only**. Look for an organized pattern in the unmarked region. Turn **Missed** back on to compare to the supplied labels. Move to a noisier view and note the extra sites. This is a post hoc inspection tool. Noise and plateaus can generate many marks. One physical peak can produce multiple sites. The marks do not identify atoms or vacancies.
