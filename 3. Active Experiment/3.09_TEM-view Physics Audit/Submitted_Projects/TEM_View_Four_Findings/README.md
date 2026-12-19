# TEM-view physics audit: four findings, each reproduced in a few lines

**Microscopy Hackathon 3, challenge 3.9** (TEM-view kit challenge 04, *physics audit*).
Solo student entry by Sakibul Islam Sazzad, University of Central Florida, Department of Electrical and Computer Engineering.
TEM-view commit `54f8bba1` (the kit's `TEMVIEW_COMMIT`).

- 2-page summary: https://docs.google.com/document/d/1ZeqNf4dSkUW57gX9Brc3Zzg9S1IGo57tqrhGRydH-H4/edit?usp=sharing
- Video (about 1 minute): https://drive.google.com/file/d/1AvlpGQPnX_pyras5vkyQLoT9EJ4DoHjk/view?usp=sharing (also in `video/`)

Each finding has a script that reproduces it with `temview_kit`, a statement of what should happen, how much it
matters, and a suggested fix. Run any script after setting up the kit (`TEMVIEW_ROOT`, `PYTHONPATH=kit`).
Three of the four came up while I solved challenges 1.9, 1.10 and 3.8 on the same twin.

![Findings](figures/fig1_findings.png)

---

## F1. Recorded TEM and STEM images carry no shot noise, at any dose, even in the "realistic" view

**Reproduce:** `python f1_noise_free.py`. Two acquisitions in a row are bit-identical at 10, 100, 1000 and
10 000 e/Å², in TEM (Au, 20 nm field) and in STEM HAADF (SrTiO₃), with `realistic=False` and `True`. The image
mean is the same 0.984 at every dose: the data are normalised intensities, not counts.

**What should happen:** at a dose D (e/Å²) and pixel area p² (Å²), each pixel holds N = D·p² electrons on average.
The shot noise variance of the mean-normalised image is then mean²/N: 0.12 at 10 e/Å² down to 1.2·10⁻⁴ at
10⁴ e/Å² for the 0.89 Å pixels (grey line in the figure). The recorded variance is exactly 0.

**How much it matters:**
- The dose knob changes nothing a script can record, so dose-limited experiments (cryo, beam-sensitive
  specimens, the 3.8 and 3.19 "few acquisitions" criteria) cannot be studied with acquired data.
- `fit_ctf` and other analyses run on noise-free images and look better than they would on a microscope.
- The kit challenges add Poisson noise themselves (challenge 03 states counts per pixel), so each user has to
  remember to do the same.

**Where it lives:** shot noise is applied only when painting the screen, in `js/render2d.js` line 88
(`if (noise) v = P.poisson(...)`). The holography, Lorentz and ED paths already apply `P.poisson` to their data.

**Suggested fix:** in `acquire()`, for TEM, STEM, diffraction and Ronchigram data, draw Poisson counts with
N = dose × pixel area (scaled by detector DQE), and return counts. Keep a `noise=False` option for teaching.

## F2. The Ronchigram does not depend on the specimen, the thickness or the stage position

**Reproduce:** `python f2_ronchigram.py`. Starting from the Au Ronchigram (defocus −50 nm), switching to Si,
graphene or SrTiO₃, changing the thickness to 60 nm, or moving the stage by 50 nm, 500 nm or 5 µm all give the
same pattern (correlation 1.000000). A 10 nm defocus change, the control, gives 0.58.

**What should happen:** a Ronchigram is the shadow image of the area under the probe. Moving the stage by more
than the probe footprint must give a new amorphous texture. A crystal must add lattice fringes and Kikuchi
features, and thickness must change the contrast.

**How much it matters:** it is invisible to a user tuning the corrector, but it changes what a learned or
scripted tuner sees. The specimen is the same fixed phase screen in every episode (seed 99, rms 0.45 rad), so
a tuner could memorise it, or model it exactly, instead of measuring the aberrations. My 3.8 entry measures
patch shifts and needs no model of the specimen, but nothing in the twin forces that.

**Where it lives:** `js/techniques.js`, `Ronch.film()`, `screen(99, 0.45)`. The cache key holds only the pixel
size and the window mass.

**Suggested fix:** seed the phase screen from the stage position (on a grid of about the probe size) and the
specimen. Scale its rms with the thickness and the mean inner potential, and add the specimen's projected
potential for crystals.

## F3. The restricted microscope reports the hidden calibration: true pixel size, camera length and ellipticity

**Reproduce:** `python f3_calibration_leak.py`. It sets a "mystery" profile (magCal 1.05, camLCal 1.037,
ellipticity 0.021 at 33°) and acquires through `tk.Sealed`, the microscope that submissions get:
- TEM: `pixel_A` 0.9375, which is 1.0500 × the nominal 0.8929;
- STEM: `pixel_A` 0.1875, which is 1.0500 × nominal;
- diffraction: `camera_length_mm_true` 1037, `ellipticity` 0.021 and `ellipticity_axis_deg` 33, word for word.

**What should happen:** a microscope reports its nominal calibration. Finding the true one is the user's job
(challenge 01 asks exactly this).

**How much it matters:** today the challenge 01 data files are clean: their sidecars hold only nominal values,
which I checked. But any live (Sealed) task that hides the instrument profile would hand out its answer in every
acquisition. Students using the exhibit also never meet a miscalibrated microscope through scripting.

**Where it lives:** `js/export.js` line 63 writes `camera_length_mm_true`, `ellipticity` and
`ellipticity_axis_deg` into `cal`. The pixel size is computed from the true magnification. `SafeAcquisition`
keeps `calibration` as is.

**Suggested fix:** export nominal values (`camera_length_mm`, `pixel_A` from the nominal field of view), and
keep the true ones in `reveal()`. Or let `Sealed` strip the `_true` and ellipticity keys and rescale `pixel_A`.

## F4. TEM-view's CTF fitter reads about 1.1 nm too far underfocus, and fails only near focus

**Reproduce:** `python f4_ctf_fit.py` (80 Au-on-carbon images, defocus −150 to −20 nm, astigmatism 0–30 nm,
noise-free and 200 e/px). `fit_ctf_image` has a median defocus error of **−1.12 nm** (noise-free) and
−1.14 nm (200 e/px) on the cases it gets right. All gross failures (more than 10 nm off) are at a true defocus
above −80 nm: 2 of 43 noise-free and 1 of 43 noisy. There are none of 37 below −80 nm.

**What should happen:** an unbiased fit, or a stated bias. With few Thon rings near focus, the fit should
report low confidence instead of a wrong defocus.

**How much it matters:** the bias is a quarter of the 5 nm defocus tolerance in challenge 03, and it moves
Scherzer focus. Removing a measured 0.5 nm bias (the size in the 3.8 task) raised my TEM alignment score from
97.0 to 99.1. In challenge 1.9 the same bias, removed by calibration, helped take the CTF score from 85.7 to
90.7. The fitter's own score does not flag the near-focus failures.

**Suggested fix:** calibrate the defocus offset of the fitter against the twin's own forward model (the bias is
constant over −150 to −20 nm). Require at least two Thon rings inside the fit range before reporting a defocus,
or check the sign and magnitude with a second fit at a known defocus step.

---

## Checked and found consistent

- **Focal spread** (`js/profile.js`): Δ = Cc · (1 + E/mc²)/(1 + E/2mc²) · √((σE/E)² + (σV/V)² + 4(σI/I)²), with
  σE = FWHM/2.355. This is the standard expression with its relativistic factor. The information limit
  √(πλΔ/2) is the usual e⁻² criterion.
- **Thon-ring positions:** my independent CTF fitter for challenge 1.9 uses χ = πλΔf k² + ½πCsλ³k⁴, with the
  sign set on twin images. On 120 twin images its median errors are −1.7 nm in defocus and +2.1 nm in
  astigmatism, so the ring positions follow the textbook CTF to within a few nm.
- **Au diffraction:** with zero ellipticity the 220, 311 and 222 spot radii agree with a = 4.078 Å to within
  my spot-centroid precision (about 0.8 %).

## Files

| File | What it does |
|---|---|
| `f1_noise_free.py` … `f4_ctf_fit.py` | One reproduction per finding; numbers in `results/` |
| `s05_figures.py` | The figure |
| `notebook.ipynb` | All four runs with outputs |

All work was done during the official hackathon window (December 15–17, 2026).
