# Challenge 1.5 — Sub-diffraction photoluminescence prediction

Predicting the photoluminescence (PL) of a wrinkled halide perovskite film from
correlated atomic force microscopy (AFM), including time-resolved electrostatic
force microscopy (trEFM), and asking honestly what the AFM-resolution
prediction is and is not evidence for.

## The short version

The PL image is optical and diffraction-limited: 22 x 40 pixels of about 500 nm
over a 20 x 10 um field. The AFM data cover the same field at 64 x 128 pixels of
about 156 nm. That is a 3.2x resolution gap, which is the same shape as
pan-sharpening in remote sensing: a sharp band guides the upsampling of a coarse
one, and the honest test is Wald's protocol: degrade the sharp data, predict the
coarse data, and check at the resolution where truth exists.

We therefore do not train a generic upscaler. We write the measurement down as a
linear forward operator

    PL_measured = A . PL_true ,    A = (optical PSF blur) then (PL pixel average)

fit a map from AFM channels to PL through A, and report every number at a
resolution where measured PL exists. Nothing in this entry claims accuracy at a
scale where no PL ground truth exists.

## How to run

```bash
# Python 3.12, numpy, scipy, scikit-learn, matplotlib, igor2
pip install igor2 scikit-learn      # into the environment python3 itself uses
./run_all.sh                 # 1 min 33 s measured, CPU only, no GPU
```

`run_all.sh` runs, in order: `src/00_features.py` (reads the 1.3 GB
instantaneous-frequency cube and extracts per-pixel features),
`src/01_controls.py` (the control battery, which must print "6 of 6"),
`src/02_predict.py` (every headline number), `src/04_matched_null.py` (a
strictly matched null for the registration search), `src/03_figures.py`
(figures). One clean pass was timed at 1 min 33 s wall with
`OMP_NUM_THREADS=3`; the same chain took about 8 minutes while the machine was
loaded by other work.
`src/03_figures.py` reads only `results/`, so no figure can disagree with a
reported number. Every number in `SUMMARY.md` and in the slides comes from
`results/controls.json` or `results/results.json`.

Scripts are run with `python3 -I`, which is our rule for anything that reads
downloaded data. `-I` also drops the user site directory, so `src/02_predict.py`
puts it back on `sys.path` explicitly for scikit-learn; `igor2` must be
importable from the interpreter's own environment.

## Data

Rajiv Giridharagopal, Madeleine Breshears, David Ginger, *Time-Resolved
Electrostatic Force Microscopy and Photoluminescence Data*, Zenodo,
DOI [10.5281/zenodo.24968106](https://doi.org/10.5281/zenodo.24968106), 2026.
Licence: **CC BY 4.0** (`cc-by-4.0` in the record metadata). The record states
the data underlie Figure 2 and Figure S2 of Breshears, Pothoof, Giridharagopal
and Ginger, "Subdiffraction imaging of carrier dynamics in halide perovskite
semiconductors: effects of passivation, morphology, and ion motion", *ACS Nano*
**19**, 27395–27405 (2025), DOI 10.1021/acsnano.5c05425. We could not open that
paper: `pubs.acs.org` returned HTTP 403, so the citation and every statement
attributed to it come from the Zenodo record description, not from the paper
itself.

Files used, all placed in `data/` (git-ignored):
`wrinkle705.ibw`, `wrinkle_region_kpfm.ibw`, `instfreq.npy`, `tfp.npy`,
`shift.npy`, `topo.npy`, `PL_brightness_ROI.npy`, `PL_brightness_raw.txt`.

**Not downloaded:** `wrinkle705_00.h5` (13.97 GB), the full trEFM acquisition.
Nothing in this entry uses it. The six `peak*/valley*_640nm_histogram_data.txt`
time-resolved PL traces are on the record but were not in our local copy, so the
PL lifetime channel is untouched here.

Helper code at <https://github.com/rajgiriUW/Hackathon2026_Support>
(`PL_Image_Processing.ipynb`, `trefm_loading.py`,
`PL_brightness_label_coords.csv`) was **read as text and never executed**, per
our own rule on downloaded code. We took three things from it: the 10 MHz
sampling rate and the sample index 4000 at which the trEFM signal starts, the
fact that the registered PL region of interest was produced by a 95-degree
`cv2.warpAffine` rotation of the raw 90 x 90 PL image, and the six labelled
coordinates.

## What we inferred about the data, and how

The challenge asks us to work out what each array is. We did, as follows.

| Array | Shape | What it is | How we know |
|---|---|---|---|
| `wrinkle705.ibw` | 128 x 64 x 4 | AFM of the trEFM region; channel 0 is `HeightTrace` | Igor wave labels in the file |
| `topo.npy` | 64 x 128 | raw, unflattened topography, metres | **bit-exact match** to channel 0 of `wrinkle705.ibw`, transposed (`np.allclose` is exact); confirms the `.npy` arrays are (row = slow axis y, column = fast axis x) |
| `shift.npy` | 64 x 128 | steady-state cantilever frequency shift, Hz (range -109 to -14) | Zenodo description; reproduced from the raw cube, see below |
| `tfp.npy` | 64 x 128 | trEFM time to first peak, seconds (86 to 110 us) | Zenodo description; magnitude is right for trEFM |
| `instfreq.npy` | 64 x 128 x 40000 | instantaneous cantilever frequency per pixel, 10 MHz, 4 ms per pixel | support repo docstring; 40000 / 10 MHz = 4 ms |
| `PL_brightness_raw.txt` | 90 x 90 | raw PL brightness, 45 x 45 um with a 40 x 40 um alignment box | Zenodo description; 45 um / 90 px = 500 nm pixels |
| `PL_brightness_ROI.npy` | 22 x 40 | the registered PL over the same 20 x 10 um as the AFM | Zenodo description; **the six organiser label coordinates index it exactly**, which fixes the row/column order and the orientation (see below) |
| `wrinkle_region_kpfm.ibw` | 256 x 256 x 4 | a *separate* 20 x 20 um KPFM scan: `HeightRetrace`, `AmplitudeRetrace`, `PhaseRetraceRetrace`, `NapPotentialRetrace` | Igor labels and the note `ScanSize: 2e-05` |

**Pixel size, the one number everything depends on.** The Igor wave header of
`wrinkle705.ibw` gives `sfA = [1.5748e-07, 1.5873e-07]` metres per pixel, which
is exactly 20 um / 127 and 10 um / 63, the Igor convention of (size)/(N-1). So
the trEFM field is 20 x 10 um at 128 x 64 pixels, i.e. **156.25 nm per AFM
pixel**, independently confirming the Zenodo description. The PL region of
interest covers the same field at 40 x 22 pixels, i.e. **500 nm in x and 455 nm
in y**. The resolution gap is 3.2x in x and 2.9x in y.

**The KPFM scan is not used.** It is a different 20 x 20 um scan with its own
drift and its own 78 nm pixels; registering it to the trEFM region is a second
registration problem we did not have time to solve honestly, so we left the
surface potential out rather than guess an alignment. This is a real omission:
surface potential is the channel most directly tied to carrier density.

**Independent check that we read the raw cube correctly.** From
`instfreq.npy` alone we computed the extreme frequency deviation after the light
pulse. It correlates with the supplied `shift.npy` at r = 0.988 over all
n = 8192 pixels. We did not use `shift.npy` to set the trigger index, the
baseline window or the sign, so this is a genuine second route to the same
physical quantity and it tells us the cube is being read as intended. Our naive
time-to-extremum does **not** reproduce `tfp.npy` (r = -0.24), so we report
`tfp.npy` as supplied and do not claim to have reproduced the organisers' time
constant.

**The region of interest is not an axis-aligned crop.** We searched all eight
`rot90`/flip orientations of the raw 90 x 90 image and every 22 x 40 window
within each (`results/results.json`, `roi_is_axis_aligned_crop_of_raw`). The
best of these still disagrees with `PL_brightness_ROI.npy` by hundreds of
counts, which is consistent with the support notebook's interpolated 95-degree
rotation. We therefore treat `PL_brightness_ROI.npy` as the organisers'
registered product and report how sensitive our result is to shifting it, rather
than re-deriving a registration we cannot validate.

**The labels are topographic, not photometric.** The support repository marks
six points `peak` or `valley`. Those names cannot refer to PL brightness: the
brightest of the six (E, 1822 counts) is labelled a valley. Both the repository
CSV and the table in the Zenodo description index `PL_brightness_ROI.npy`
exactly at the stated (row, column), which is how we fixed the index order. We
use the labels only as an independent registration check against topography.

## The point spread function, stated as an assumption

The PSF is the physical core of this entry and we cannot measure it. The PL
emission is 640 nm (the file names say so). The objective numerical aperture is
not in the Zenodo record, not in the support code, and the paper that would say
is behind a 403. We therefore **assume a Gaussian PSF with FWHM 450 nm**, which
is 0.51 lambda / NA for NA = 0.73, and sweep the assumption from 250 nm to
750 nm (NA 1.3 down to 0.44). The sweep is in `results/results.json`
(`psf_sweep`) and in figure 3: the held-out skill and the shape of the predicted
map are nearly flat across that range, because at this sampling the 500 nm PL
pixel itself contributes as much blur as the optics do. Readers should take the
map as "PL deconvolved under a 450 nm Gaussian PSF", not as a PSF-free truth.

## Method

1. **Forward operator.** `A` is built explicitly as a dense 880 x 8192 matrix:
   each row is a PL pixel footprint (an area-weighted box over 3.2 x 2.9 AFM
   pixels) convolved with the Gaussian PSF, normalised to sum to one. Because
   `A` is linear, a linear model in the AFM features is automatically the
   PSF-constrained fit, and the null space of `A` (what the microscope cannot
   see) is available for inspection.
2. **Model.** PL at AFM resolution is a ridge-regularised linear combination of
   eight AFM channels (topography, frequency shift, tfp, and five features we
   derived from the raw trEFM cube: baseline frequency, extreme deviation, time
   of that extreme, integrated deviation, recovery time constant). The fit
   minimises `|| A (F w) - PL_measured ||^2` over the training PL pixels only.
   The ridge strength was fixed at 1e-2 in the control script, before the
   measured PL was fitted, and never changed.
3. **Why linear.** A random forest or Gaussian process trained on *blurred*
   features and applied to *sharp* features extrapolates outside its training
   distribution, which is exactly the failure a tree ensemble cannot report. We
   therefore keep the random forest (400 trees, scikit-learn 1.8.0) as a baseline
   at PL resolution, where it is honest, and use the linear operator for the
   sub-diffraction map, where it is the only model whose behaviour under `A` we
   can state. A quadratic model with all 44 squares and pairwise products is
   reported alongside it.
4. **The null space is damped, not invented.** The map has 8192 unknowns and `A`
   sees 880 numbers, so most of the map is unconstrained by the PL. We add a
   roughness penalty on the *map* (not just the weights) whose strength was
   chosen on planted truth alone, where it lifts map recovery from R² = 0.344
   to 0.511 in the weak-signal regime, and never on the measured PL. On the real
   data it cuts the map's standard deviation from 159 to 115 counts while moving
   the PSF residual only from 0.799 to 0.810, which is the signature of a penalty
   acting inside the null space of `A`.
5. **Uncertainty.** A block bootstrap over PL column blocks gives a per-pixel
   standard deviation (`results/pl_prediction_sd.npy`), plotted in figures 2
   and 4. It covers the sampling error of the weights. It does **not** cover the
   null-space ambiguity, which no amount of resampling can.

## Evidence, and what it is worth

Every claim is tested at a resolution where measured PL exists.

* **Leave-one-block-out, spatial.** Five column blocks across the 20 um axis,
  with a two-PL-pixel buffer so no test pixel shares a PSF footprint with a
  training pixel. Random pixel splits would leak badly here: neighbouring PL
  pixels are blurred copies of each other.
* **A null that respects the autocorrelation.** Two smooth fields correlate by
  chance, so the null is 200 phase-randomised PL surrogates with the identical
  power spectrum, pushed through the identical scripts.
* **Wald's protocol.** Degrade everything by 2x, fit at 1.0 um, apply at 500 nm,
  and ask how much of the *detail* that the coarsening removed is recovered.
  Bicubic upsampling predicts zero detail by construction, which is the baseline.
  This tests one octave coarser than the diffraction limit; it does **not** test
  below it, and we do not pretend otherwise.
* **Planted truth before real data.** Six controls, frozen before the measured
  PL was fitted: operator nulls, recovery of known weights through the full
  production path, a fine AFM-invisible component that must *not* be recovered,
  a null plant with no AFM dependence, a 625 nm feature shift that must be
  caught, and a check that the comparator itself can fail. All six pass; the
  numbers are in `results/controls.json` and figure 1.

**Headline numbers** (n = 880 PL pixels, 5 spatial blocks). At the registration
supplied with the data, no AFM model beats predicting the mean: all eight
channels give held-out R² = −0.112, while interpolating the measured PL across
each held-out block with no AFM at all gives +0.061. Wald's protocol recovers
none of the removed detail (correlation −0.028). Two adjustments improve matters,
both searched against this same held-out score. Shifting the PL grid by
(−227, −250) nm raises it to +0.112, and blurring the AFM channels by a further
300 nm raises it to +0.022; together they reach +0.158. Read the next paragraph
before believing any of those three numbers.

**How significant is any of that? Not significant.** `src/04_matched_null.py`
exists because the first registration scan chose the ridge strength inside the
training folds while the 200 surrogate scans used a fixed one, and that asymmetry
alone turned a p of 0.29 into 0.020. The corrected picture:

| Test (n = 880, 5 blocks) | Real R² | p | still uncorrected |
|---|---|---|---|
| all AFM, supplied offset, matched nested surrogates | −0.112 | 0.14 | nothing |
| 300 nm extra blur, supplied offset, matched | +0.022 | 0.020 | 7 blur lengths searched, so p ≤ 0.14 |
| best of 81 offsets, matched, not search corrected | +0.112 | 0.010 | the 81-offset search |
| best of 81 offsets, search corrected, ridge fixed both sides | −0.110 | **0.29** | nothing |
| best offset + 300 nm blur | +0.158 | 0.015 | 81 offsets and 7 lengths |

The fully matched *and* search-corrected test (nested selection on both sides
across all 81 offsets) costs about 2.3 million fits and was not run; p = 0.010
and p = 0.29 bracket it. **Nothing in this entry clears a search-corrected
null**, and +0.022 is in any case below the +0.061 that interpolating the PL
alone achieves. The lesson we did not expect: a hyperparameter chosen inside the
training folds bought enough apparent skill in this small autocorrelated field to
flip a conclusion, and only a null put through the identical procedure caught it.

The organisers' own labels point the same way on registration: the three points
marked `peak` and the three marked `valley` do not separate in topography at
their stated coordinates (mean standardised height 0.07 against 0.14, n = 3 and
3, far too few to carry a significance claim on their own).

See `SUMMARY.md` for the rest and `results/results.json` for all of them.

## Figures

| File | What it shows |
|---|---|
| `fig1_controls.png` | the six controls on planted truth, before any real fit |
| `fig2_inputs_and_prediction.png` | AFM channels, the measured PL, our map, its uncertainty |
| `fig3_evidence.png` | the six tests: held-out skill, registration, Wald, extra blur, PSF sweep, the two searched adjustments |
| `fig4_what_afm_adds.png` | our map against a bicubic upsample, and a line profile: what the AFM adds here is mostly pixel noise |
| `fig5_headline.png` | a two-panel version of the evidence, legible at slide size |

**Maps written to `results/`.** `pl_prediction_afm_resolution.npy` is the main
one (raw channels, supplied registration). `pl_prediction_unpenalised.npy` is the
same without the roughness penalty, `pl_prediction_psf_constrained.npy` is the
version forced to reproduce the measured PL exactly, `pl_prediction_diffusion500nm.npy`
is the smooth one obtained after 500 nm of extra blur (it correlates 0.72
with a bicubic upsample of the measured PL), and
`pl_prediction_best_registration.npy` uses the searched offset and the 300 nm
smoothing. `pl_prediction_sd.npy` is the bootstrap uncertainty of the main map.

## Isomorphic sources

* Pan-sharpening and Wald's protocol: L. Wald, T. Ranchin, M. Mangolini,
  "Fusion of satellite images of different spatial resolutions: assessing the
  quality of resulting images", *Photogrammetric Engineering and Remote
  Sensing*, 1997. We could not open the paper or confirm its volume and page
  numbers from any source we reached, so we cite it by title and journal only
  and attribute to it only the degrade-and-test idea, which we implement from
  first principles rather than following the paper's recipe.
* Deconvolution with a measured forward operator: standard, and the reason the
  PSF-consistency residual is reported.

## Credits and AI-use statement

Data by Giridharagopal, Breshears and Ginger (CC BY 4.0). Challenge by Rajiv
Giridharagopal, University of Washington. Helper conventions from the
organisers' support repository, read but not executed. The code, the control
battery and the text in this folder were written by an AI assistant (Claude)
working from the challenge text, the data and the sources listed above, under
human direction; the human directed the scope, the honesty rules and the
schedule. No result here was taken from the AI's memory: every number is
produced by a script in `src/` and stored in `results/`.
