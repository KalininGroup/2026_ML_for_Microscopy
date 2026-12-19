# TEAM ONE: Short Pulse, Hot Film

[![Code license: AGPL v3](https://img.shields.io/badge/license-AGPL_v3-blue.svg)](LICENSE)
[![Content license: CC BY-SA 4.0](https://img.shields.io/badge/content-CC_BY--SA_4.0-lightgrey.svg)](https://creativecommons.org/licenses/by-sa/4.0/)

**Microscopy Hackathon 3, Challenge 2.9 (Waviks, Inc.)**

Read our 2-page scientific report in **[docs/Waviks_Laser_Heating_Report.pdf](docs/Waviks_Laser_Heating_Report.pdf)** (LaTeX source [docs/report.tex](docs/report.tex)).

In situ transmission electron microscopy (TEM) studies crystallize amorphous tungsten selenide (WSe<sub>x</sub>) films with 10 ms laser pulses. We ask whether a 300 µs pulse at the same 9.2 mW still heats the film enough to be worth testing. A nonlinear 2D axisymmetric heat model, calibrated on published continuous-wave (CW) electron energy-loss spectroscopy (EELS) temperatures, predicts that on MoSe<sub>2</sub> the 300 µs pulse keeps 74% [69, 81] of the temperature rise and ends 64 K [49, 77] cooler at the hole center, in 80 of 80 paired parameter draws. These are model predictions: no pulsed temperature measurement exists for this setup.

## Headline Results

All cases at 9.2 mW, starting from 298 K. Brackets give the [10th, 90th] percentile over 80 paired parameter draws (seed 42). Source: [results/summary.json](results/summary.json).

| Case | Nominal T(0) | Draws: T(0) | Share of CW rise | End dT/dt | Time ≥ 450 K | ΔT film | ΔT contact |
|---|---:|---:|---:|---:|---:|---:|---:|
| Graphene, 10 ms | 407.7 K | 404 [381, 425] K | 94.5% | 1.0 K/ms | 0 | 9.7 [5.7, 16.6] K | 1.1 [0.8, 1.6] K |
| MoSe<sub>2</sub>, 10 ms | 532.9 K | 548 [514, 594] K | 94.8% | 1.8 K/ms | 9.83 ms | 71 [44, 100] K | 28 [15, 50] K |
| **MoSe<sub>2</sub>, 300 µs** | **462.5 K** | **482 [448, 533] K** | **66.4%** | **70.4 K/ms** | **0.139 ms** | **64 [40, 94] K** | **26 [15, 47] K** |
| Paired, 10 ms minus 300 µs | 70.4 K | 64.4 [48.7, 76.8] K | | | about 70 times | 6.2 [3.4, 9.4] K | 1.3 [0.8, 2.4] K |

T(0) is the hole-center temperature at pulse end. 450 K is a reference level, not a measured crystallization onset. ΔT film is hole center minus film edge; ΔT contact is film edge minus the silicon nitride (SiN<sub>x</sub>) rim.

- **Calibration.** The EELS data (bare MoSe<sub>2</sub>, 77 K mount, Figure S10 of Liu et al. 2021) give 16.65 K/mW; the model matches with 16.68 K/mW using one absorbed-power factor, c<sub>cal</sub> = 0.122. Leave-one-power-out root-mean-square error (RMSE) is 31.0 K.
- **Support versus film.** At 300 µs the SiN<sub>x</sub> rim ends 56 K [41, 70] cooler than at 10 ms. The 2.5 µm suspended film equilibrates in about 0.03 µs, so the in-film drop shrinks by only 6.2 K. Pulse width sets the support temperature, not the profile inside the hole.
- **Numerical checks.** Zero-power drift is 0.0 K, the energy-balance error is 5.9 × 10<sup>−15</sup>, the closed-form disk solution is matched to 0.021%, and mesh and time-step refinements move the 300 µs result by 0.02 K and 0.10 K.
- **Movies.** On graphene (Movie S1), registered Fourier periodicity at frame 80 is 4.6 times the untreated frame (median 4.9 over the five 9.2 mW frames). On MoSe<sub>2</sub> (Movie S2), the substrate lattice peak is already strong at 0 mW and frame 80 is only 1.4 times higher. Both movies follow cumulative power staircases, so they do not show what a single pulse does.
- **Design map.** If 300 µs at 9.2 mW turns out too cool, 13.1 mW at the nearest grid point (251 µs) restores the 10 ms peak (533 K); the SiN<sub>x</sub> conductivity range spans 11.4 to 13.6 mW.

**Recommendation.** Test 300 µs at 9.2 mW on MoSe<sub>2</sub> in four arms (sham at 0 mW, 300 µs, 1 ms, 10 ms) on fresh randomized holes with matched electron dose. Score a blinded count of newly ordered precursor area in registered images before and after a single pulse. Lattice fringes cannot separate new precursor order from the MoSe<sub>2</sub> lattice, so the count should use high-angle annular dark-field (HAADF) Z-contrast or the W EELS signal; both are available on the laser-equipped Zeiss Libra 200MC that Liu used (Liu, PhD thesis, University of Tennessee, 2021).

**Main limitation.** Every temperature rests on one CW calibration taken on bare MoSe<sub>2</sub> at 77 K and applied to coated films pulsed from 298 K. A ±20% change in c<sub>cal</sub> moves the 300 µs center from 428 to 498 K. The model holds film composition fixed, although Liu measured Se/W changes under the laser. The 5.2 and 3.7 µm spot radii already include the elongation from a ~45° sample tilt (Wu et al., *Microsc. Microanal.* 24, 647, 2018); using the 40° value of this study instead moves the recalibrated 300 µs center by 2.3 K. Sub-pulse temperature cannot be measured on this instrument, because it has no pulsed cathode; a CW EELS series on a coated film from a 298 K mount is the practical test of the calibration transfer.

## Fresh-Clone Installation

Works on Linux or macOS with Python 3.10+. The four starter-kit CSVs are bundled in `src/mic3/starter_data/`, so tests and simulations run from a fresh clone without the gitignored `data/` directory.

```bash
git clone https://github.com/TEAM-ONE-AI/mic3-waviks-2.9.git
cd mic3-waviks-2.9
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[dev]"
```

## End-to-End Reproduction

```bash
# 1. Physics, conservation, convergence and CLI tests (11 tests)
pytest -q

# 2. Full pipeline: EELS calibration, three pulse cases, 80-draw paired Monte Carlo,
#    design map and movie analysis. Downloads Movies S1 and S2 (about 47 MB) into data/movies/
#    and writes results/summary.json plus results/figures/fig0 to fig5.
python -m mic3.cli --download-movies

# 3. Report figures (docs/figures/); needs the movies from step 2 and prints every plotted number
python scripts/make_report_figures.py

# 4. Report PDF (LuaLaTeX with the Geist, Geist Mono and Newsreader fonts installed)
make report

# Optional: explore one pulse (power in mW, width in µs, lateral beam offset in µm)
python -m mic3.cli --substrate MoSe2 --power-mw 12.0 --pulse-width-us 300 --beam-offset-um 0.0
```

## Repository Layout

- `docs/` holds the 2-page TEAM ONE report ([Waviks_Laser_Heating_Report.pdf](docs/Waviks_Laser_Heating_Report.pdf), source [report.tex](docs/report.tex)), its figures and the brand assets.
- `src/mic3/` is the core package:
  - [`thermal.py`](src/mic3/thermal.py) contains the finite-volume heat equation, CW EELS calibration with cross-validation, the paired Monte Carlo ensemble, the design map and the solver checks.
  - [`movies.py`](src/mic3/movies.py) downloads the movies, calibrates the scale bars, registers frames by Fourier phase correlation and scores periodicity with region-shift controls and line profiles.
  - [`cli.py`](src/mic3/cli.py) runs the pipeline and the single-pulse explorer; [`plotting.py`](src/mic3/plotting.py) draws `results/figures/`; [`data.py`](src/mic3/data.py) resolves the starter CSVs; [`provenance.py`](src/mic3/provenance.py) logs literature parameters.
- `scripts/` contains [`make_report_figures.py`](scripts/make_report_figures.py), which draws the report figures.
- `results/` holds [summary.json](results/summary.json) and the analysis figures.
- `provenance/` records where each literature parameter comes from ([PROVENANCE.md](provenance/PROVENANCE.md), [provenance.jsonl](provenance/provenance.jsonl)).
- `tests/` contains the pytest suite ([test_thermal_physics.py](tests/test_thermal_physics.py)).

## References

- C. Liu, Y.-C. Lin, M. Yoon, Y. Yu, A. A. Puretzky, C. M. Rouleau, M. F. Chisholm, K. Xiao, G. Eres, G. Duscher and D. B. Geohegan, "Understanding Substrate-Guided Assembly in van der Waals Epitaxy by in Situ Laser Crystallization within a Transmission Electron Microscope", *ACS Nano* 15, 8638–8652 (2021), doi:[10.1021/acsnano.1c00571](https://doi.org/10.1021/acsnano.1c00571).
- Literature parameters (thermal conductivities, the O'Donnell and Chen exciton parameters of Tongay et al. 2012, and the spot geometry) are logged with quotes and DOIs in [provenance/PROVENANCE.md](provenance/PROVENANCE.md).
