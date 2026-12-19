# Sub-diffraction photoluminescence prediction: what the data support, and what they do not

**Challenge 1.5 · ML for Microscopy Hackathon 3 · data DOI 10.5281/zenodo.24968106 (CC BY 4.0)**

## Problem and idea

Photoluminescence (PL) of a wrinkled halide perovskite film is measured optically
at 500 nm pixels over 20 x 10 um; the correlated AFM, including time-resolved
electrostatic force microscopy (trEFM), covers the same field at 156 nm pixels.
Reconstructing PL at AFM resolution across that 3.2x gap is pan-sharpening, and
the honest test is Wald's protocol: degrade the sharp data, predict the coarse
data, check where truth exists (Wald, Ranchin and Mangolini, *Photogrammetric
Engineering and Remote Sensing*, 1997; we could not open the paper, so we
implement the idea and cite nothing further from it). Instead of a generic
upscaler we write the measurement down as an explicit linear forward operator,

> PL_measured = A · PL_true, A = (Gaussian PSF, FWHM 450 nm) then (average over the 500 nm PL pixel),

build it as a dense 880 x 8192 matrix, and fit the AFM-to-PL map **through** A.
Emission is 640 nm but the objective numerical aperture is in none of the sources
we could open, so the PSF is an assumption, swept over FWHM 250 to 750 nm. A is
linear, so the model is the PSF-constrained fit by construction.

## The controls came first

Before the measured PL was fitted once, six controls were frozen and run
(`results/controls.json`, figure 1). All six pass:

| Control | Measured | | Control | Measured |
|---|---|---|---|---|
| Operator nulls, 880 rows | 0 exactly; error 5.6e-16 | | Null plant: PL not from AFM | held-out R² = **−0.055** |
| Planted weights, Poisson noise, n = 8192 | map R² = **0.988**, weights within 17% | | AFM shifted 4 px = **625 nm** | R² 0.988 → **−0.037**; twin 0.988 |
| Fine field the AFM cannot see, 40 counts | R² = **−0.148**, as it must be | | Comparator fed a mismatch | R² = −1.02; residual 1.00 vs 0.00 |

The machinery recovers a known answer and refuses a corrupted one, which does not
make what follows free of our own geometric assumptions; see Limits.

## Evidence (n = 880 PL pixels, 5 spatial blocks, 2-pixel buffer)

Splits are **spatial column blocks**, never random pixels: neighbouring PL pixels
are blurred copies of each other and leak.
**1. At the supplied registration, no AFM model beats the mean.**
| Model | Held-out R² | RMSE | | Model | Held-out R² | RMSE |
|---|---|---|---|---|---|---|
| all 8 AFM channels | **−0.112** | 108.8 | | quadratic, 44 features | −0.416 | 122.7 |
| topography only | −0.277 | 116.6 | | predict the mean | 0.000 | 103.1 |
| static AFM (topography + shift) | −0.321 | 118.5 | | interpolate the PL (**no AFM**) | **+0.061** | 100.0 |
| time-resolved channels only | −0.346 | 119.6 | | random forest, 400 trees | -0.354 | 120.0 |

Against 200 phase-randomised PL surrogates with the identical power spectrum, put
through the identical nested procedure, p = **0.14**. Blocks cut along the other
axis give −0.030. In-sample R² is 0.362: the model fits and does not transfer.

**2. Wald's protocol recovers none of the detail.** Fit at 1.0 um, predict at
500 nm: the full map reaches R² = 0.202, but of the detail that coarsening
removed (32.2 counts rms) the prediction recovers nothing, correlation
**−0.028**. Bicubic upsampling scores 0 on detail by construction, so the AFM
model does not beat it. This tests one octave *coarser* than the diffraction
limit; below it no test is possible.

**3. A registration offset of about a quarter of a micron looks likely, and is
not proven.** Over 81 offsets the score peaks at **(−227, −250) nm**, rising from
−0.112 to **+0.112**. Two tests bracket its significance: matched but not
corrected for the search, p = 0.010; search corrected but with the ridge strength
fixed on both sides, p = **0.29**. The test in between costs about 2.3 million
fits and was not run, so we claim nothing from it. Our first attempt reported
p = 0.020 only because the real scan chose its ridge strength inside the training
folds while the surrogates did not: that asymmetry alone manufactured the
significance, the sharpest methodological lesson here. The challenge text says
the PL is not aligned, so an offset is the premise, not a discovery. The six
`peak`/`valley` points in the organisers' repository agree weakly, failing to
separate in topography at their stated coordinates (0.07 against 0.14, n = 3, 3).

**4. What little skill there is appears only after about 300 nm of extra blur.**
Smoothing the AFM channels before the fit moves the score from −0.112 (none)
through **+0.022 at 300 nm** back to −0.392 at 1200 nm. Widening the assumed PSF instead does the same
thing in the same direction (across FWHM 250 to 750 nm the score climbs from
−0.179 to +0.013, maps correlated at r ≥ 0.994), and that is the caveat:
smoothing the features by L then applying A is close to using a wider PSF, so
this cannot separate carrier diffusion from a broader PSF or from interpolation
blur in the rotated region of interest. What it does say is that no model built
on the 156 nm AFM pixel beats one built on a few hundred nanometres.

**5. Nothing here survives a search-corrected matched null.** With the 300 nm
smoothing at the supplied registration the score is +0.022 at p = 0.020 against
200 surrogates run through the identical nested procedure, but 300 nm was the
best of seven lengths chosen on this same score, so the honest bound is p ≤ 0.14
and +0.022 is still below the PL-only +0.061. Both corrections together reach
+0.158 (p = 0.015 before correcting for 81 offsets and 7 lengths), twice searched
and not defended. No AFM model in this entry clears a search-corrected null.

## The map we deliver, and the reason to distrust it

`results/pl_prediction_afm_resolution.npy` holds 8192 pixels, standard deviation
115 counts against 103 in the measured PL, with a per-pixel bootstrap standard
deviation of 27.5 counts (200 resamples). The roughness penalty damping the part
of the map the PL cannot constrain was calibrated on planted truth alone (README,
"Method"). **It should not be believed as a sub-diffraction measurement.** The
map is pixel-rough where the measured PL is smooth (figure 2), because the fit is
dominated by a near-cancellation between two highly collinear channels rather
than by the wrinkle morphology that visibly tracks the PL. The strongest single
channel is topography, r = +0.24 at PL resolution; every time-resolved channel is
weaker than |r| = 0.12.

**Limits, including one we cannot test.** The raw PL pixel is 500 nm (45 um over
90 pixels), so the 22 rows of the region of interest span 11 um while the Zenodo
description and the AFM both say 10 um. We assumed 455 nm rows to reconcile them.
If the rows are really 500 nm, the vertical scale is wrong by 10%, up to 0.5 um
at the edges, comparable to the 625 nm shift our control shows is fatal, and a
translation search cannot absorb it. We searched neither rotation nor scale. The
KPFM surface potential, tied most directly to carrier density, is a separate
20 x 20 um scan with its own drift, left out rather than guessed. The 14 GB
`wrinkle705_00.h5` and the six time-resolved PL traces were not in our local
copy, so PL lifetime is untouched. PL contrast is 6% of the mean, and one region
of one film is one sample.

**What this is worth.** Not the map, but the finding that a confident-looking
sub-diffraction map can be produced here with no held-out skill, the battery that
shows it, and two leads for whoever has the alignment data we lack: the region of
interest looks displaced by about 250 nm, and whatever relation exists lives at a
few hundred nanometres of blur rather than at the AFM pixel. Neither clears a
search-corrected null, and we would rather hand over that sentence with the
machinery that produced it than a map that looks like physics.
