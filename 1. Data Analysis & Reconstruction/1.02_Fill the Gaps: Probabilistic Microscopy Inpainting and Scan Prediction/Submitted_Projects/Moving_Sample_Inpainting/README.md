# Fill the Gaps on a moving sample: probabilistic SICM inpainting and scan prediction

Entry for challenge **1.2 Fill the Gaps: Probabilistic Microscopy Inpainting and
Scan Prediction**, ML for Microscopy Hackathon 3.

Scanning ion conductance microscopy is slow, so a frame takes minutes and the
living cell underneath keeps moving. This entry treats a sparse scan as a
**filtering problem in time**: predict the surface from the previous frame,
measure a few lines, update, and say how wide the remaining uncertainty is.
Everything is CPU-only: about six minutes on 44 cores, about two and a half
hours on three.

## What is in here

| Path | What it is |
|---|---|
| `src/common.py` | reader, mask generator, metrics, every reconstructor, uncertainty model |
| `src/CONTROLS_FROZEN.md` | the control battery, written down before real data was touched, with the amendment that followed the first run |
| `src/controls.py` | the controls: planted surfaces, corruptions, nulls, mutation tests |
| `src/run_bench.py` | masked-pixel benchmark; on `dev` it also fits the uncertainty model and the conformal quantiles |
| `src/check_metrics.py` | cross-check of the metric code against scikit-image and numpy |
| `src/run_scanpred.py` | scan prediction: which lines to measure in the next frame |
| `src/run_tiff.py` | spatial-only check on the TIFF frames, which are outside the sequences |
| `src/check_sigma_leak.py` | proves no truth from inside a gap reaches the uncertainty model |
| `src/time_method.py` | measures what one frame costs |
| `src/gate_negative.py` | breaks the headline comparison on purpose and demands it turn against us |
| `src/run_pixelruns.py` | the seventh damage type, scored once with everything already frozen |
| `src/tune_gp.py` | grids the GP baseline's kernel on development data so the comparison is fair |
| `src/recalibrate.py` | marginal and two conditional conformal schemes, scored by stratum |
| `src/motion_persistence.py` | how much the motion in one interval predicts the next |
| `src/summarise.py` | turns the per-frame CSVs into the tables the write-up cites |
| `src/make_figures.py` | the four figures |
| `results/` | every number quoted anywhere in this entry |
| `figures/` | `fig1_panels.png`, `fig2_methods.png`, `fig3_calibration.png`, `fig4_scanpred.png` |
| `SUMMARY.md`, `SUMMARY.pdf` | two-page write-up |
| `slides/deck.json`, `slides/fill_the_gaps.pptx` | three slides |

## How to run

```bash
JOBS=3 IMAGES_ZIP=/path/to/Images.zip ./run_all.sh
```

`run_all.sh` unzips the data into `data/` (git-ignored), runs the control
battery first and stops if any control fails, then the development benchmark,
then the held-out benchmark, then scan prediction, then the unseen-data check,
then the tables and figures. `JOBS` is the number of worker processes; the
per-frame work is independent, so it scales almost linearly. On three cores the
whole thing takes about two and a half hours; with `JOBS=44` it takes about six
minutes.

The numbers reported here were produced by exactly these scripts with
`JOBS=44` on one 48-core compute node, because the local machine was busy. The
script is unchanged and runs on a single machine; only the worker count
differs. The control battery and the metric cross-check were run on both
machines and pass on both.

Reconstructing one 200 x 300 frame costs about 2 s (small holes), 3.5 s (one
large region) or 10 s (skipped lines) on a single core at 75 % missing, median
of 6 held-out frames; `src/time_method.py` re-measures it into
`results/timing_per_frame.json`. The scan interval in this
dataset is 500 s, so the arithmetic is not the bottleneck. The gate needs two biharmonic
solves, one for the surrogate on the previous frame pair and one for the frame
itself, which is the most likely reason the line masks are the slow case; that
attribution was not profiled. The machine was running other work at the time,
so these are upper bounds.

Environment: numpy, scipy, scikit-image, pillow, matplotlib. Verified on
Python 3.12 with numpy 1.26.4, scipy 1.15.3, scikit-image 0.26.0, and on
Python 3.11.7 with scipy 1.11.4 and scikit-image 0.22.0. No machine-learning
framework, no training, no pretrained weights, no GPU.

## Data

Ayar, Z., Penedo, M., Shi, J., Drake, B., Fantner, G. **SICM images dataset**.
Zenodo, record 24306933, published 2025-10-13. The record lists DOI
`10.1002/smtd.202501080` and licence **CC BY-SA 4.0**; its description reads
"Open-source SICM images data — LBNI — IBI — EPFL". Downloaded as
`Images.zip` (44 MB) and used unmodified.

Because the licence is CC BY-SA 4.0, any redistribution of the images or of
derived images must carry the same licence and credit the authors above. The
code in this repository is MIT (see `LICENSE`); that covers the code only, not
the images.

What the archive contains, as measured (`src/run_bench.py` indexes it):

- **391 PNG frames**, named with a timestamp, 200 × 300, 16-bit, grouped into
  **7 recording sessions** at a **500 s cadence**; all 391 are distinct by hash.
- **198 TIFF frames**, no timestamps, 197 distinct by hash, **none** matching
  any PNG frame. They are mixed: 126 are 200 x 300 single-channel like the PNG
  frames, 27 are 256 x 256 single-channel, and 45 are 256 x 256 with three
  channels (`results/tiff_survey.json`). Only the 126 that match the PNG
  geometry are used, as an unseen-data check for the spatial half of the method
  only; the other 72 are left out because the mask generator and the metric
  conventions here assume one channel at 200 x 300.
- one notebook and one `Thumbs.db`, both ignored. Nothing downloaded was run.

Every frame spans exactly 0–65535, so the exporter min-max stretched each frame
independently and **no absolute height survives**. All errors here are therefore
in units of the per-frame range, and normalised errors are quoted as
RMSE divided by the frame's own standard deviation. No nanometre figure is
claimed. PSNR and SSIM use a data range of 1.0 on that per-frame scale; SSIM is
a 7 × 7 uniform-window local map averaged over the missing pixels only.

## Splits

| Split | Sessions | Frame triplets at 500 s |
|---|---|---|
| development | 2020-06-04, 06-05, 06-09, 06-10, 06-11 | 204 |
| held out | 2020-06-16, 2020-06-17 | 37 |

Splitting by session, not by frame, matters: consecutive frames correlate at
Pearson r 0.979–0.992, so a random frame-level split would leak the answer.
Frames separated by a recording gap are excluded, so every pair is exactly
500 s apart.

The uncertainty model is fitted on 2020-06-04 to 06-10 and its conformal
quantiles are calibrated on 2020-06-11, both inside the development split. The
held-out benchmark was then run twice: once with the untuned GP baseline, and
once more after that baseline's kernel was tuned on development data, which
made the comparison harder for us rather than easier. No parameter or method of
ours changed between the two runs, and every number reported here comes from
the second.

**Disclosure.** The held-out sessions were not touched exactly once. While the
code was being debugged, `run_scanpred.py` was smoke-tested on four held-out
triplets instead of development ones, and a draft of figure 4 was drawn from
that four-triplet file, so the ordering of all six line-choice strategies on
held-out data was seen before the final run. What changed afterwards was two
figure labels, made more accurate (the oracle is not an upper bound on every
strategy, so it is no longer labelled as one). No threshold, parameter or
method choice was changed from it. The production method and the uncertainty
model were chosen and fitted on development data only. The scan-prediction
numbers reported here come from the full 37-triplet run.

## Method

1. **Predict.** Fit `cur ≈ a · prev + b` by least squares **on the measured
   pixels only**, which also absorbs the per-frame stretch. That affine-matched
   previous frame is the prior.
2. **Update.** On the measured pixels, the innovation is `cur − prior`.
   Spread it into the gaps by coarse-to-fine normalised convolution: a gap
   takes the finest innovation scale that has measured support nearby. The
   posterior is `prior + filled innovation`, and **measured pixels are returned
   untouched**, so the reconstruction never contradicts the data that was
   actually scanned.
3. **Gate.** The temporal prior is not always right. Replay the *same* mask on
   the previous frame pair (t−2 → t−1), score the temporal and spatial routes
   on pixels whose truth is known because t−1 was already scanned, and blend by
   least squares. Nothing from frame t enters the gate.
4. **Uncertainty.** A per-pixel σ, log-linear in three features available at
   prediction time: distance to the nearest measured pixel, how much the sample
   moved between the two previous frames, and local roughness of the measured
   pixels. Split-conformal quantiles of |error| / σ then turn σ into intervals
   at 50, 80, 90 and 95 %.
5. **Scan prediction.** Lines for frame t are chosen from frames t−1 and t−2
   only, by five strategies plus an oracle upper bound that is allowed to see
   frame t and is reported as a bound, not a method.

## Honesty notes

- The STEM half of the challenge is **not addressed**: this dataset is SICM
  only, so no lattice-preservation claim is made.
- The method assumes the two previous frames are fully measured, which matches
  a reference scan followed by sparse scans. A fully sequential variant, where
  every frame is sparse, is not evaluated.
- The starter kit's `evaluate.py` was **read, not run**, and the metric code
  here follows its conventions so that the numbers are comparable: masks are
  `True` where the pixel is missing, `data_range` is the ground truth's
  max minus min (exactly 1 for these frames), SSIM is scikit-image's default
  7 x 7 uniform window with sample covariances averaged over the missing pixels,
  PSNR is `10 log10(range^2 / MSE)`, and MAE, max error, NRMSE as RMSE over the
  range, gradient-magnitude correlation, Wasserstein distribution distance and
  the uncertainty-against-error correlation are reported as that script does.
  Its radial-spectrum error is not reproduced. `src/check_metrics.py` checks
  this implementation against scikit-image and numpy on 8 trials: SSIM agrees
  exactly, PSNR to 1.4e-09, Pearson r exactly.
- The GP baseline's squared-exponential kernel **was tuned on development data**,
  on an 8 x 4 grid over length scale and noise, 51 frames, line masks only
  (`results/gp_params.json`, `src/tune_gp.py`): length 8.0 rows, noise 1e-2,
  against the untuned guess of 3.0 rows and 1e-3. Its kernel was not tuned on the
  hole or region masks, so on those it remains an untuned reference.
- The six mask types in the main benchmark are regularly skipped lines,
  randomly skipped lines, dropped pixels, small square holes, one large region
  and a scan that stopped early. The challenge also names "pixel runs". That
  type was added after the method, the gate and the σ model were frozen, and is
  scored separately in `results/table_pixelruns_held.json` by
  `src/run_pixelruns.py`; it is not folded into the headline average, because
  the σ model was never fitted with it.
- Downloaded files were treated as data. The notebook in the archive was read,
  not executed; nothing in the archive was unpickled or run.

## Nearest prior work

Ayar, Penedo, Drake, Shi, Leitao, Krawczuk, Miljkovic, Radenovic, Ban, Cevher
and Fantner, "Deep-Learning-Assisted SICM for Enhanced Real-Time Imaging of
Nanoscale Biological Dynamics", *Small Methods* **9**(12), 2025,
doi 10.1002/smtd.202501080. Same group, same instrument and the dataset used
here. Their abstract, which is what was read, reports a partial-convolution
neural network trained on SICM images and their masks, reconstructing frames
from selectively skipped scan lines and cutting acquisition time by 30-63 %.
The full text was not read, so no comparison of numbers is made.

This entry differs in three ways. It trains nothing, so there is no training
set to keep separate and nothing to retrain when the sample changes. It carries
a calibrated per-pixel uncertainty rather than a point reconstruction. And it
tests the part their abstract does not claim: whether choosing *which* lines to
skip from the previous frames beats skipping them evenly.

## AI use

Written with Claude (Anthropic) acting as the builder: it wrote the code, ran
it, and drafted the text. Every number in this entry is produced by a script in
`src/` and stored in `results/`; none was written by hand.
