# How much motion reaches the detector?

[Change the conditions offline](Compare.html) · [Original plan](Protocol.md) · [Amendment](Amendment.md) · [Summary](results/summary.csv) · [Measurements](results/shifts.csv.gz) · [Comparison with Datta et al.](Datta%20comparison.md)

We moved titanium in opposite directions by 10 pm in a simulated SrTiO₃ crystal. The localization U-Net measured **9.77 pm of the 20 pm difference**. With the projected oxygen moved along with titanium, it measured **20.09 pm**. A Gaussian image fit showed the same contrast. The detector sees the intensity of a projected column. A known atomic displacement and the movement of that intensity peak are different quantities.

![The response is near half when only Ti moves, and near one when the whole column moves.](response.svg)

## A paired measurement

We take the centre minus the mean of four corner positions. The signed response is the change in that displacement along the imposed shift, divided by twice the shift magnitude. Cross-talk uses the perpendicular component. Both signs share the sampling phase and noise quantiles. Each reading needs all five sites within two pixels of their prescribed positions. We require both signs and both filter settings for the paired comparison. Detection receives images alone.

The primary setting uses 15.625 pm per pixel, a 500-count peak scale plus a 2% pedestal, no tilt or astigmatism, and Ti alone. The values below are medians over four sampling phases on each of two axes. Each phase and axis contributes its mean over 16 matched cells. All 128 cell comparisons were available for each method. These are repeated measurements on one simulated lattice.

| Readout | Raw gain | Smoothed gain | Raw absolute cross-talk |
|---|---:|---:|---:|
| ParticleLocSeg localization U-Net | 0.489 | 0.478 | 0.016 |
| Challenge peak finder | 0.522 | 0.553 | 0.055 |
| Local Gaussian fit | 0.504 | 0.499 | 0.006 |

For Ti alone, we used the raw noise-free Gaussian image fit as the comparator. Its gain was 0.503. The median paired gain change of the U-Net relative to this fit was −0.026. None of the three methods met the planned harm rule at the primary setting. A noiseless fit to a simulated image serves as a comparator. It cannot establish real atom positions.

The unit-response test applies to the whole-column and analytic controls. A cell passes if its signed gain lies from 0.9 to 1.1 and absolute cross-talk is at most 0.1. Missing measurements fail. At the same dose and shift, 97 of 128 raw and 100 of 128 smoothed U-Net measurements passed for the whole column. The Gaussian fit passed 127 and 128 respectively. A near-unit median can coexist with many individual failures.

## Sensitivity

* For Ti alone, the raw U-Net gain at 5, 10 and 20 pm rose from 0.450 to 0.489 to 0.594. A constant multiplier would miss this change. The raw noise-free Gaussian fit also varied, from 0.408 to 0.503 to 0.626. The finite difference cancels a constant offset. It does not imply a linear response or identify a scattering mechanism.
* At ±10 pm it was 0.579 under −6 mrad beam tilt, 0.600 under +6 mrad and 0.459 under 30 Å of twofold astigmatism. These settings were applied separately.
* With ideal optics and coarser 21.764 pm sampling, the gain fell to 0.399 at 500 peak counts. At the original sampling it was 0.480 without noise and 0.497 at 50 counts. The counts are a noise model, with shared quantiles between opposite shifts. No claim follows about an experimental dose.
* One secondary setting triggered the harm rule for the starter under negative tilt, coarser sampling, ±10 pm and 500 counts. It is an exploratory observation among many settings.

## Does the difference follow the detector axis?

This is a post hoc consistency check prompted by the external model review. With no noise at ±10 pm, the raw U-Net returned 0.398 on x and 0.533 on y for titanium. At the primary count level those values were 0.411 and 0.559. The pooled result hides that difference.

We transposed each noiseless sampled image before inference, transposed the resulting probability map back and repeated localization. The two Ti gains became **0.403 and 0.541**. The Gaussian fit stayed at 0.503 on both axes to three decimals. The difference did not swap axes with the network. The original x and y runs used different subpixel phases, and only four per axis. The result cannot establish an intrinsic directional bias in the detector. A follow-up should pair the phases across axes explicitly.

[Per-phase orientation audit](results/orientation.csv) · [Code](orientation.py). Run `python -I -B studies/shift-study/orientation.py` in the detector environment after rebuilding the phase table. It asserts agreement with the original unswapped means. The shifted whole-column control used ideal optics only. These checks reuse the same simulated fields.

## Read the evidence

[Phase and axis means](results/phase.csv) precede aggregation. The [summary](results/summary.csv) contains separate x, y and pooled rows. Each metric is aggregated separately. A median of paired differences need not equal a difference of medians. The [zero offsets](results/zero.csv) give mean displacement in pm at zero imposed shift and the number available. [Example input and positions](results/example.npz) includes a seven-image stack. Coordinates are x then y, in pixels.

For Ti-only conditions, scaled values divide by the matched noise-free raw Gaussian gain when it exceeds 0.2. For the other controls they use one. The script flags a pooled scaled gain decrease of at least 0.10 with increased absolute scaled error, at least half the cells available on each axis, and the same direction of change and error on each axis. A blank flag indicates insufficient support or an axis-specific row. The pre-run rule required agreement between axes. The aggregation script makes that interpretation explicit. Counts of passes use all eligible cells as the denominator, independently for each processing choice.

The [pre-run record](protocol.lock.json) and [amended readout record](amendment.lock.json) preserve both versions. The initial readout is [archived](pre-amendment-read.py). The amended version used Fourier interpolation, a sign and axis check, and the revised comparator. It was recorded after the optical rendering started and before detector scoring. Summaries and visualizations came later.

## Rebuild

From the repository root, leave `STEM_SIM` unset for this quick check. Python 3.12+ suffices.

```sh
python -I -B studies/shift-study/summarize.py
python -I -B studies/shift-study/explore.py
```

For inference, copy the 64 `scene*.npz` files to an empty working directory. Alternatively generate them there with [abTEM](https://abtem.github.io/doc/user_guide/walkthrough/scan_and_detect.html) 1.0.12 and ASE 3.30.0 using render.py. Use the fixed [ParticleLocSeg code](https://github.com/benke97/ParticleLocSeg) and [weights](https://doi.org/10.5281/zenodo.10887716) consistent with the [existing detector hash checks](../pairs/evidence/Learned/detector.py). The weights folder must contain `ParticleLocSeg/models.py` and `weights_localization_model.pth`. The two Python environments in this PowerShell example are separate. The readout used NumPy 2.5.1, SciPy 1.18.0 and PyTorch 2.13.0+cu130.

```powershell
$env:ASROOT = (Get-Location).Path
$env:STEM_WEIGHTS = 'D:\ParticleLocInputs'
$env:STEM_SIM = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $env:STEM_SIM | Out-Null
Copy-Item shift-study/results/scene*.npz $env:STEM_SIM
# To regenerate tiles instead, omit Copy-Item and run the following in the abTEM environment.
# python -I -B studies/shift-study/render.py
python -I -B studies/shift-study/read.py
python -I -B studies/shift-study/summarize.py
```

The forward model uses an ideal periodic static lattice, elastic multislice scattering, a 200 keV beam and an annular detector from 60 to 110 mrad. It omits thermal diffuse scattering, source spread, scan distortion, defects and thickness variation. No claim of experimental accuracy, unique mechanism or universal calibration follows. To test that stronger claim, compare multiple independent specimens and acquisition conditions against independent position references.
