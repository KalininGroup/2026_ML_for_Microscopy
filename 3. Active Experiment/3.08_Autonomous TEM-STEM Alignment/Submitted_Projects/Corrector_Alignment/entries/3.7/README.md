# 3.7 (TEM-view challenge 1, Track A): mystery-A recovered by simulation

Team: Vadim Pascua - UW Chemistry, Raftery Lab; Batool Mutawe - UW Applied Mathematics. Code: `calib/fit.py` (fitter), `calib/twin.py` (renders the three acquisitions). Submission: `mystery-A.profile.json`.

## Method

Each mystery acquisition is re-rendered on the twin with trial profile values and compared in a space that ignores the rest:

- **Diffraction** (camLCal, ellip, ellipAng): log radial profiles in 36 azimuthal sectors. Grid on camLCal, then on ellipticity and axis, then least squares.
- **HAADF SrTiO3** (magCal, scanAspect, scanShear, sourceSize): the low-passed image itself, grid on magCal × aspect, then shear, then least squares. The twin draws the same crystal every time, so real space pins the scan geometry. Tried and dropped: the log power spectrum (wrong magnification basin, 0.937 for a true 0.971) and indexed Bragg vectors (eight {110} peaks from two mirrored orientations made the indexing flip between renders).
- **Focal series** (CsUnc, focal spread, convTEM): the five low-passed frames, with the pixel size from the STEM magCal. Radial power spectra (first try) got Cs right but left the envelope in a flat valley (convTEM at its bound, focal spread off 2x).
- **Cc and dE:** the twin uses them only through the focal spread (`js/profile.js` `focalSpread`), so the data fix their product, not each one (audit finding 6). We fit the spread and report the (Cc, dE) pair with the best expected score along that curve under a uniform prior.

## Validation on instruments with known answers

Three random profiles drawn from the allowed ranges, rendered with Poisson noise at 200 counts/px, fitted blind, scored with `score_profile.py` (`calib/val3.txt`):

| | Draw 0 | Draw 1 | Draw 2 |
|---|---|---|---|
| Total | 80.8 | 77.6 | 79.1 |

Mean **79.2** (the default profile scores about 5). CsUnc, magCal, camLCal, scanAspect, scanShear and sourceSize score 97-100 on every draw; ellipAng 96; ellip 77 on the draw printed in full. What is lost is Cc and dE (7-70, the product is all the data hold) and convTEM on one draw (17).

## mystery-A

| CsUnc | Cc | dE | convTEM | magCal | camLCal | ellip | ellipAng | sourceSize | scanAspect | scanShear |
|---|---|---|---|---|---|---|---|---|---|---|
| 2.327 mm | 1.675 mm | 0.51 eV | 0.105 mrad | 0.9687 | 1.0466 | 0.0367 | 25.9° | 0.839 Å | 1.0395 | -0.69° |

Focal spread 39.4 Å. With these values the twin reproduces the data at correlation 0.99 on all five TEM frames, 1.000 on HAADF and 0.91 on the log diffraction pattern. The default profile scored against this estimate gives 6.2, in line with the organizers' "about 5".
