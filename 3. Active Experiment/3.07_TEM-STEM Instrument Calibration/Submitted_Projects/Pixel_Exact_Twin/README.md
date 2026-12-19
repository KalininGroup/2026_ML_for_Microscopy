# Pixel-exact twin calibration: recovering a hidden TEM/STEM instrument profile

**Microscopy Hackathon 3, challenge 3.7: TEM/STEM Instrument Calibration (TEM-view, Track A).**
Sakibul Islam Sazzad, University of Central Florida (solo, student team).

The mystery instrument recorded three things: a five-image TEM focal series of gold on amorphous
carbon, a gold diffraction pattern and a HAADF-STEM image of SrTiO₃. The task is to recover the 11
hidden fields of its TEM-view profile.

The key observation is that TEM-view renders **the same specimen area, atom for atom, every time**:
two simulations with identical settings correlate at r = 1.000, and with the default instrument the
simulation already correlates with the mystery STEM image at r ≈ 0.7. So the data do not need to be
reduced to radial power spectra or peak positions. Each acquisition is compared with the twin **pixel
by pixel, with the exact Poisson likelihood** of the recorded counts (mean 200 per pixel, as the
README states). The fit then uses every photon of information the data carry.

## Result on mystery-A

| Field | Fitted | What constrains it |
|---|---|---|
| CsUnc | 2.327 mm | Thon-ring positions across the focal series |
| Cc | 1.54 mm | focal spread only (see below) |
| dE | 0.54 eV | focal spread only (see below) |
| convTEM | 0.105 mrad | defocus-dependent spatial-coherence envelope |
| magCal | 0.9688 | SrTiO₃ lattice (STEM), refined again on the TEM specimen scale |
| camLCal | 1.0470 | gold reflection radii |
| ellip, ellipAng | 0.0339, 24.1° | reflection positions around the ring |
| sourceSize | 0.86 Å | HAADF peak sharpness |
| scanAspect, scanShear | 1.0395, -0.69° | SrTiO₃ lattice vectors |

The fitted twin explains the data down to the noise. The Poisson deviance per pixel at the optimum is
1.001 (TEM), 0.997 (STEM) and 0.903 (diffraction); a value of 1.0 means the residual is pure
shot noise. The fitted defocus offset is 0.0 nm, so the nominal defoci are correct.

Submission file: `results/mystery-A/mystery-A.profile.json`.

## Validation: 12 instruments with known answers

The answer key for mystery-A is hidden, so the method is tested on twelve synthetic instruments. Each
one draws all 11 fields uniformly from the allowed ranges and is recorded exactly like mystery-A
(`s00_make_synthetic.py`). The organizers' own `score_profile.py` scores the fits.

| | Mean score | Range |
|---|---|---|
| This method | **83.5** | 79.1–88.2 |
| Default instrument | 13.5 | |

Mean score per parameter (100 = exact):

| CsUnc | Cc | dE | convTEM | magCal | camLCal | ellip | ellipAng | sourceSize | scanAspect | scanShear |
|---|---|---|---|---|---|---|---|---|---|---|
| 99 | 23 | 20 | 88 | 99 | 100 | 99 | 98 | 99 | 96 | 99 |

RMS error over the 12 instruments, the uncertainty to expect on a new instrument:

| CsUnc | convTEM | magCal | camLCal | ellip | ellipAng | sourceSize | scanAspect | scanShear | focal spread |
|---|---|---|---|---|---|---|---|---|---|
| 0.0005 mm | 0.0030 mrad | 0.00004 | 0.00002 | 0.00004 | 0.25° | 0.002 Å | 0.0002 | 0.004° | < 1 % |

Nine of the eleven fields score 88–100. The other two, Cc and dE, cannot be separated with these data,
and that is a property of the data, not of the fit.

## The one thing these data cannot tell: Cc versus dE

In TEM-view (as in a real microscope) chromatic effects enter the TEM image only through the focal
spread Δ = Cc·√[(σE/E)² + (σV/V)² + (2σI/I)²]. The focal series measures Δ very precisely: on the 12
test instruments the fitted Δ matches the true Δ within 1 %. But any (Cc, dE) pair on the same Δ
curve produces identical images, and diffraction and HAADF-STEM do not depend on either. So the method:

1. reports Δ with its error;
2. submits the (Cc, dE) pair that **maximizes the expected challenge score** over all pairs that are
   consistent with the measured Δ and inside the allowed box (Monte Carlo over a uniform prior); and
3. also writes `mystery-A.consistent.profile.json`, where Cc lies exactly on the measured Δ curve. This
   is the profile to use as a working twin, because it reproduces the measured Thon-ring envelopes.

Separating the two needs one more measurement: a zero-loss-peak EELS spectrum gives dE directly,
and then Cc follows from Δ. Figure 4 shows the degeneracy for mystery-A.

## How the fit works (`s01_fit.py`)

The fit runs in three stages, each a small likelihood fit on the twin (about 0.1 s per simulated
acquisition):

| Stage | Data | Free parameters |
|---|---|---|
| 1 | diffraction | camLCal, and ellipticity as (e·cos2θ, e·sin2θ), which has no singularity at e = 0 |
| 2 | HAADF-STEM | magCal, scanAspect, scanShear, sourceSize |
| 3 | TEM focal series | CsUnc, Cc at a reference dE (that is, Δ), convTEM, a common defocus offset, magCal |

Each stage does the same three things:

- a **coarse grid** over the parameters that can have several minima (lattice matching is periodic,
  and Thon rings alias);
- a **pattern search** to the pixel-level optimum, then **Newton steps** with a finite-difference
  Hessian;
- the same Hessian gives a Laplace (Cramér–Rao) covariance.

magCal is measured twice, by STEM and by TEM, and the two estimates are combined by inverse variance.
The Hessian errors are lower bounds: the twin's bilinear resampling makes the likelihood slightly
rough at very small steps. The validation therefore quotes the **empirical RMS errors** above as the
honest uncertainty.

One full fit takes about 3–5 minutes on one CPU core.

## Figures

- `figures/fig1_mystery_fit.png`: mystery-A data, the fitted twin and the normalized residuals for
  all three acquisitions. The residuals look like white noise.
- `figures/fig2_thon_rings.png`: radially averaged power spectra of the five focal-series images.
  The data, the fitted twin and the default twin are overlaid.
- `figures/fig3_benchmark.png`: score per parameter on the 12 known instruments.
- `figures/fig4_cc_de.png`: the measured focal-spread curve in the (dE, Cc) box and the submitted pair.

## Run it

```bash
git clone https://github.com/Advanced-EM/TEM-view.git
git -C TEM-view checkout 54f8bba11a448ea0872020695580ede2923d27b8
git clone https://github.com/Advanced-EM/TEM-view-hackathon-2026.git
export TEMVIEW_ROOT=$PWD/TEM-view
export PYTHONPATH=$PWD/TEM-view-hackathon-2026/kit
pip install -r requirements.txt   # numpy, matplotlib (Node.js 20+ runs the simulator)
python run_all.py                 # ~40 min on 2 cores: synthetic set, 13 fits, scores, figures
python s01_fit.py path/to/mystery-A   # fit one dataset only (~4 min)
```

Edit the `KIT` path at the top of each script if your kit clone is somewhere else.
`calibration.ipynb` walks through the results and figures.

## Files

| File | What it does |
|---|---|
| `s00_make_synthetic.py` | 12 random instruments recorded like mystery-A, with their answer keys |
| `s01_fit.py` | the three-stage likelihood fit and its uncertainties; writes the profile JSONs and `fit_report.json` |
| `s02_score.py` | scores the synthetic fits with the organizers' scorer; also RMS errors and error coverage |
| `s03_figures.py` | the four figures |
| `run_all.py` | everything, in order |

## Licenses and credit

- My code is MIT (see `LICENSE`).
- TEM-view and the hackathon kit are © Roberto dos Reis and are used under the TEM-view hackathon
  license. This repository does not redistribute them: clone them as shown above.
- The mystery-A data belong to the kit and are not copied here.
- The scoring uses the kit's `score_profile.py`, unchanged.

## Timeline

All work was done during the official hackathon window (December 15–17, 2026).
