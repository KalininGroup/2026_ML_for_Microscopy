# 3.7 TEM/STEM instrument calibration (TEM-view challenge 1, mystery-A)

**Submission:** `mystery-A.profile.json` (TEM-view profile format). Diagnostics: `mystery-A.profile.diag.json`.

| parameter | fitted | how |
|---|---|---|
| magCal | 0.96873 | TEM focal series (0.96873) and HAADF-STEM (0.96874) agree to 1·10⁻⁵ (two independent fits) |
| CsUnc | 2.3268 mm | TEM focal series |
| convTEM | 0.1058 mrad | TEM focal series, χ² profile σ ≈ 0.0008 mrad (`profscan.json`) |
| focal spread Δ | 38.70 Å | TEM focal series |
| Cc, dE | 1.854 mm, 0.52 eV | Δ-curve point that maximises the expected score (see below) |
| camLCal | 1.04704 | Au diffraction |
| ellip, ellipAng | 0.03381, 24.09° | Au diffraction (3 angles) |
| sourceSize | 0.863 Å | HAADF-STEM SrTiO₃ |
| scanAspect, scanShear | 1.0395, −0.686° | HAADF-STEM SrTiO₃ |

Fit quality: TEM correlation 0.9786 against a Poisson noise ceiling of ~0.979 (χ²/N ≈ 1.0). STEM correlation 0.9965.

## Validation: 86.9 mean on 8 random hidden instruments (`validate.py`, `validate.log`)

`validate.py` draws a random instrument uniformly in the allowed ranges and simulates the same three acquisitions with
Poisson noise. It then runs the whole pipeline blind and scores with the official `score_profile`:

| case | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | **mean** |
|---|---|---|---|---|---|---|---|---|---|
| total | 86.5 | 81.1 | 80.9 | 88.6 | 96.9 | 81.9 | 98.2 | 81.3 | **86.9** |

Per-parameter means: CsUnc 99.8, magCal 98.9, camLCal 99.6, ellip 97.8, ellipAng 98.4, sourceSize 98.6,
scanAspect 98.4, scanShear 99.6, convTEM 90.1, **Cc 39.2, dE 35.7**.

## Method (`pipeline.py`)

Every acquisition of the twin is deterministic: same specimen region, no noise in the simulation itself. So we fit in
**image space**: render the same acquisition with trial parameters and maximise the Pearson correlation with the data.
There are three independent sub-fits:

1. **TEM focal series** (5 defoci): magCal → CsUnc → (Cc at fixed dE) → convTEM by coarse scans, Nelder–Mead on all
   four, then a **profile scan over convTEM** with Cc re-optimised at each value, and a final Nelder–Mead.
   convTEM and the focal spread trade off along a long, flat valley. Without the profile scan Nelder–Mead stopped in
   the valley (validation case 2 scored 73.8; after the fix, 80.9).
2. **Au diffraction**: camLCal, ellip and ellipAng by Nelder–Mead on a log + high-pass image correlation.
3. **HAADF-STEM SrTiO₃** (corrected): a grid over magnification, aspect and shear, then Nelder–Mead with sourceSize; the
   camera calibration and ellipticity come from step 2.

## Physics insight: Cc and dE are not separately identifiable

In TEM-view, Cc and dE enter **only** through the focal spread Δ = Cc·rel·√((dE/2.355/E)² + dVV² + 4dII²) (`profile.js`).
No acquisition in the dataset (or anywhere in the twin) depends on Cc and dE separately. The data fix Δ and nothing more: a curve in the
(Cc, dE) plane. We therefore choose the point on that curve that **maximises the expected score** under a uniform
prior over the allowed box (Monte Carlo, `choose_cc_de`), instead of an arbitrary point. That explains the ~37 mean
on Cc and dE in validation: the best that any method can do without extra information, unless it guesses the prior.
**This is a finding for the organisers:** scoring Cc and dE separately rewards luck. Scoring Δ would reward measurement.

## Bug found in our own pipeline (fixed)

The profile writer rounded every value to 6 decimals, which turned dII = 5·10⁻⁷ into 0.0. A twin loaded with that
profile would compute a different focal spread from the one fitted. dII is not scored, but the profile must reproduce
the data. It is now written with 7 significant digits, and the re-run (`mystery-A.v2.profile.json`, now the submission)
reproduces the earlier fit to 1·10⁻⁴ in every parameter.

## Reproduce

```bash
cd t3.7 && source ../.venv/bin/activate        # TEM-view at ../tv/TEM-view (commit 54f8bba), kit at ../tv/TEM-view-hackathon-2026
python pipeline.py ../tv/TEM-view-hackathon-2026/challenges/01-twin-vs-reality/data/mystery-A mystery-A.profile.json   # ~4 min
python validate.py 8                            # ~10 min per synthetic instrument
```
