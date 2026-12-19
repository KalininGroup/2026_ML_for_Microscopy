# Challenge 1: twin vs. reality

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Advanced-EM/TEM-view-hackathon-2026/blob/main/notebooks/01_twin_vs_reality.ipynb)

A digital twin is only as good as its match to one real instrument. TEM-view describes an instrument with a
profile (`tem-view-profile/1`, JSON). It includes:
- spherical and chromatic aberration (`CsUnc`, `Cc`);
- energy spread (`dE`) and illumination semi-angle (`convTEM`);
- high-voltage and lens-current stability;
- magnification and camera-length calibrations (`magCal`, `camLCal`);
- projector ellipticity (`ellip`, `ellipAng`);
- STEM source size and scan distortions (`sourceSize`, `scanAspect`, `scanShear`);
- EDS resolution and holography coherence.

The exhibit can load a profile file, so a calibrated profile becomes a twin anyone can use.

## Track A: the mystery instrument (scored exactly)

`data/mystery-A/` holds data recorded on a twin whose profile is secret:

| File | What | Sensitive to |
| --- | --- | --- |
| `tem_focal_series.npz` | 5 TEM images of gold on amorphous carbon, defocus −150 to −30 nm (nominal) | `CsUnc`, `Cc`, `dE`, `convTEM` (Thon ring positions and envelopes) |
| `diffraction_au.npz` | diffraction of gold nanoparticles, nominal camera length 1000 mm | `camLCal`, `ellip`, `ellipAng` |
| `stem_haadf_sto.npz` | probe-corrected HAADF-STEM of SrTiO₃ [001], 5 nm field | `sourceSize`, `scanAspect`, `scanShear`, `magCal` |

`README.json` gives the settings and the nominal calibrations, as an operator would know them. It also lists the
fields to fit, with their allowed ranges. The data carries Poisson noise (about 200 electrons per pixel).

**Submit:** `mystery-A.profile.json`, a TEM-view profile with your values. Start from `tem.profile()` and change
the fields.

**Score:** each parameter scores `100·exp(−|error| / tolerance)`, and the total is the mean (see
`score_profile.py`).

| Parameter | Tolerance |
| --- | --- |
| Cs | 0.05 mm |
| Cc | 0.15 mm |
| dE | 0.08 eV |
| convTEM | 0.015 mrad |
| magCal, camLCal, scanAspect | 0.005 |
| ellip | 0.003 |
| ellipAng | 5°, weighted by how elliptical the projector is |
| sourceSize | 0.1 Å |
| scanShear | 0.3° |

The default instrument scores about 5.

**Good approaches** fit by simulation: render the same acquisitions on the twin with trial parameters, and
compare in a space that ignores what you don't fit (radial power spectra, peak positions, lattice vectors). Use
whatever optimizer works: gradient-free search, Bayesian optimization, or a learned inverse model. The starter
notebook fits Cs and Cc on a coarse grid; make that fast and accurate, then do the rest.

## Track B: real data (judged)

Fit a profile to real data from a microscope you have access to, or to an open dataset with known settings. Then
report what the twin cannot reproduce, with evidence: where the fitted simulation and the data disagree, and why
you think so.

**Recommended data** (record the settings, kV, magnification, defocus and camera length, alongside):
- a through-focus series of amorphous carbon or gold on carbon;
- a diffraction pattern of a known polycrystal;
- an atomic-resolution HAADF image of a known crystal.

**Judged on:**
- physical insight;
- quality of the fit and honest uncertainties;
- discrepancies that are specific and reproducible.

**Submit:** your profile JSON, your notebook, and a short report. Open discrepancies as TEM-view issues
("Twin vs. reality discrepancy" template).
