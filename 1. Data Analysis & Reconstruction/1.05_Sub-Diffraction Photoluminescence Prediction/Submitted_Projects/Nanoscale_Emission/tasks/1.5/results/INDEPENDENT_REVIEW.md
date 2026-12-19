# Task 1.5 · Independent review of the completion criterion

Reviewed project: `/home/fpitlovic/Documents/mic3-runs/pl-brightness` (left unchanged: 128 files, identical sha256 before and after).
Review folder: `/home/fpitlovic/Documents/mic3-runs/pl-brightness-review-20261217T1640Z` on Karla, 2026-12-17.

- `run/` fresh run of the frozen code (20 of 20 frozen hashes match), all products written here
- `checks/` reviewer scripts; none import the project's `src/`
- `evidence/` logs and reports named below

No model search, no new arm, no external submission. The only network request was a read of the public Zenodo record.

## Verdict

The completion criterion is met for reproducibility. A fresh run from the organizer inputs reproduces the
registered data, brightness map, uncertainty, held-out errors, six-curve analysis, figures and exports
with zero numerical difference. The height-only result qualifies and is corroborated by code I wrote
separately. The size of the gains and several interpretive statements are less certain than written (objections 1 to 9).

## Reproduced

| Item | Result | Evidence |
|---|---|---|
| 15 input digests | md5 and size match the live Zenodo record, before and after the runs; mode and mtime unchanged; `instfreq.npy` sha256 matches its cache name | `digests_before.log`, `digests_after.log`, `zenodo_record_24968106.json` |
| Fresh run, stages 01 to 07 via `run_all.sh`, then 11, 10, 08, 09 invoked explicitly | every stage exit 0, 28 minutes | `review_run.log` |
| Stage products against the originals | 5 npz files (167 arrays) and 7 json files: maximum difference 0 | `check_E_compare.log` |
| Deliverables and figures | 12 deliverables identical; 7 figures byte-identical | `check_E_compare.log` |
| Held-out scores, my scorer, key read from the organizer file | fixed baseline 106.06 / 93.09 / 99.79; height only 89.26 / 60.84 / 76.38; selected 82.00 / 57.58 / 70.85 (columns / rows / pooled) | `check_B_scoring_FRESH_run.json` |
| `hillclimb verify`, hash-checked frozen problem | baseline 99.7865 three times, spread 0; height only 76.3829; selected 70.8511; shuffled control 112.746 | `hillclimb_frozen_verify.log` |
| `hillclimb verify`, bundle rebuilt from the fresh run | 99.7865 three times; 70.8511; 76.3829 | `hillclimb_rebuilt_verify.log` |
| Selection and folds | same eight folds, same per-fold registration and channel picks, same all-data pick (h + slope + published shift) | `check_B_scoring_*.json`, key `selection` |
| Uncertainty | ±72 and ±140 counts (68 % and 95 %); coverage 58 % and 87 %; inflation 1.28 | `check_B_scoring_FRESH_run.json` |
| Six decays | mean decay times reproduced to 0.01 ns by exhaustive profile likelihood | `check_C2_decays_profile.json` |
| Trace claims | r = 0.989 dip against published shift, scale 5.24, r = 0.993 h5 shift, r = −0.005 h5 tfp against published tfp | `check_G_traces.json` |

## Prediction-to-score correspondence

- `predictions.npz['y']` equals `PL_brightness_ROI.npy` exactly; Hillclimb `folds.json` and `key.json` equal the written fold definition and the organizer values.
- The same predictions scored against a flipped or permuted key give 108 to 143 counts against 70.85. A lag scan puts the best match of height-only and selected predictions at zero displacement.
- The fixed baseline matches best at a three-row displacement (r 0.57 against 0.30), consistent with the 0.94 µm shift the registration finds.
- The exported fine map, blurred and projected by my own forward model, matches the exported optical projection within 0.007 counts on 360 fully supported pixels (0.058 for the sharp bound). Flipped maps miss by 77 to 109 counts. (`check_F_deliverables_FRESH.json`)
- The model receives training brightness only; held-out entries are NaN inside `fit_predict`, so any use would propagate.

## Spatial separation

- Guard of 2 pixels: held-out and training crop pixels share 0 raw pixels in every fold. Guard 1 shares 6, guard 0 shares 88. (`check_A_geometry.json`)
- The guard separates measurement noise, not the unexplained brightness field. Held-out residuals of the selected procedure correlate 0.29 to 0.66 at a lag of three pixels and 0.53 at ten rows in the column split. (`check_B_scoring_FRESH_run.json`, key `residual_autocorrelation`)

## Independent corroboration of the height-only result

Shift and blur by grid search on training pixels, straight line in blurred KPFM height, my own crop operator, same folds and guard (`check_D_independent_height.json`):

| | Columns | Rows | Pooled |
|---|---:|---:|---:|
| Reviewer re-implementation | 88.46 | 67.54 | 78.70 |
| Worker, registered linear height | 91.21 | 67.57 | 80.26 |

All-crop optimum: shift −0.25, −1.0 µm, blur 0.7 µm (worker −0.24, −0.94, 0.67). Flipped orientations reach r ≤ 0.59 and a 0.667 µm pixel reaches 0.35, against 0.78.

## Untouched observations

None remain with AFM support.

- The 264 raw pixels outside the crop were scored by the worker (stage 05 ran twice with identical values). Exposure: seen once by the worker, replayed here. Replay 78.13 counts, r = 0.768. My re-implementation on 230 of them: 81.4 counts, r = 0.78. Height only; the strips adjoin the crop. Whether earlier runs used these pixels cannot be checked.
- Integrated counts of the six decays against crop brightness: r = 0.22 (Zenodo coordinates) and 0.40 (GitHub), n = 6. Uninformative. Exposure: files opened and totals stored by the worker, comparison not reported.

## Objections

1. **Freeze follows scoring.** `frozen.sha256` was written at 17:22:25 CET. `evaluation.json` (17:14) and all four Hillclimb logs (17:08 to 17:18) are older. `model.py` was last changed at 16:57. How often the outer folds were scored before that is not recorded. The replay shows determinism, not pre-registration. (`original_mtimes.txt`)
2. **Intervals are too narrow.** The 4 × 4 pixel bootstrap blocks are shorter than the residual correlation length. With 8 to 16 blocks (envelope of three layouts): height only against fixed baseline −23.4 (−41.3 to −6.8; reported −33.4 to −12.6); selected against height only −5.5 (−11.3 to −1.1; reported −8.5 to −2.8); trace features −11.7 (−17.7 to −5.2; reported −15.6 to −8.1). Signs hold. Per fold, height only beats the fixed baseline in 7 of 8 (last column block is 15 counts worse); selected beats height only in 6 of 8.
3. **Decay conclusion is label-dependent.** The UW notebook's final plot groups valley1, peak1, valley3 as "Peaks" and peak2, valley2, peak3 as "Valleys". Under that grouping the worker's own values separate: 14.8 to 15.0 ns against 12.5 to 14.5 ns, difference 1.4 ns. The separation holds in 4 of the worker's 6 window and background variants, in the UW notebook's own fit recipe and in a model-free 1/e time. Under file names the difference is 0.25 ns. RESULTS.md reports only the latter. With three against three, a given split separates by chance one time in ten. (`check_C3_decay_grouping.log`)
4. **Noise floor is weaker than stated.** "1.0 to 1.3 times the mean" comes from `scratch/noise.py`, binned by the pixel's own brightness. Unbinned, the same script gives 1.50; second differences inside the crop give 1.6 to 1.7. The 27.15 floor assumes unit-gain Poisson counting; the image allows up to about 35. No pipeline stage computes this. (`worker_scratch_noise_rerun.txt`, `check_F_deliverables_FRESH.json`)
5. **Hillclimb key is only nominally private.** The sandbox hides `private/` (probe scored 8315.77), but every held-out value is in the public `data/folds.json` (probe scored 0). The frozen solutions do not read it, so `verify` is sound. A search on this problem would not be. (`hillclimb_rebuilt_verify.log`, `checks/probes/`)
6. **`run_all.sh` is not the whole pipeline.** It omits 08, 10 and 11. `deliverables/` and the section 3 intervals are not regenerated by the documented command. Stages 08 and 10 ignore `PLB_OUT`. `frozen.sha256` does not pin 05, 06, 07, 10, 11; three of them were edited after the freeze. Their outputs still reproduce.
7. **Archived 70.57 is not reproduced.** The 14 % and 18 % reductions in `BE_DELUSIONAL.md` compare against a number from other code and an unknown split. Like for like on row blocks: 93.09 to 60.84 and 57.58.
8. **Registration is defined by brightness.** Zenodo calls the crop "the same region, 20 × 10 µm". The fit puts it 0.94 µm lower, leaving 292 of 880 optical pixels without trEFM support. No landmark separates misregistration from a physical offset between brightness and height. The notebook's 60 µm image size, which conflicts with Zenodo's 45 µm, is not mentioned; the data reject it.
9. **Minor.** Edge classes use the all-data registration. One of the "empty" layers in `wrinkle705.ibw` is all-infinite, not zero. The fold-refit spread (24.1 counts) is listed in section 5 but is not in the exported total SD.

## Still uncertain

- Size of the gain from the frequency shift and of the selected procedure over height alone.
- Anything in the fine map below about 2 µm, and the absolute level in the left quarter and right edge.
- The true noise floor, hence the "40 %" figure (40 to 45 % over the plausible range).
- Whether the six decays differ between peaks and valleys.
- The physical time axis of the decays. The file axis is the better supported: the last bin holds 0.19 to 0.38 of a tail bin, as expected for a 1000 ns period at 0.256 ns per bin.
- Generalisation beyond this one field.
