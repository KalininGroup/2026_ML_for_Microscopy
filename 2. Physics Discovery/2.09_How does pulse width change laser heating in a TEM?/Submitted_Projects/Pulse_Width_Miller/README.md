# MicroscopyHackathon2026-2.9In-situTEM-laser-TeamTIBML

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/tommycwong/MicroscopyHackathon2026-2.9In-situTEM-laser-TeamTIBML/blob/main/Hackathon_inSituLaserSim.ipynb)

**Team TIBML:** Garrett Miller (gmille62@vols.utk.edu), Tommy Wong (cwong13@vols.utk.edu)

Machine Learning for Microscopy Hackathon 3 submission for prompt 2.9: **How does pulse width change laser heating in a TEM?**

A transient 2D heat-conduction model of 785 nm laser pulses on suspended graphene and MoSe₂ monolayers (with an a-WSeₓ precursor) on a holey SiNₓ TEM grid. It predicts the temperature during and after 10 ms and 300 µs pulses, and links the predictions to the crystallisation seen in the movies.

## Data source

Movies and experimental data from:

Chenze Liu, Yu-Chuan Lin, Mina Yoon, Yiling Yu, Alexander A. Puretzky, Christopher M. Rouleau, Matthew F. Chisholm, Kai Xiao, Gyula Eres, Gerd Duscher, David B. Geohegan; *Understanding Substrate-Guided Assembly in van der Waals Epitaxy by in Situ Laser Crystallization within a Transmission Electron Microscope.* ACS Nano 25 May 2021; 15 (5): 8638–8652. https://doi.org/10.1021/acsnano.1c00571

## Quick start

1. Click the Colab badge above, or open `Hackathon_inSituLaserSim.ipynb` in Jupyter.
2. Run All. The notebook runs top to bottom, and the Figure S10 EELS data are embedded.
3. Requirements: `numpy`, `scipy`, `pandas`, `matplotlib`, `opencv-python`. The first cell installs any that are missing.
4. The movies (`nn1c00571_si_002.mp4`, `nn1c00571_si_003.mp4`) and `movie-frame-pulse-map.csv` are in this repo. Keep them next to the notebook, or let the first cell download them.
5. Results are cached, so reruns are fast.

## Running your own case

- **Control cell:** set the power and pulse width.
- **Custom-case cell:** runs any substrate (graphene or MoSe₂), power and pulse width.

## What the model does

- **Geometry:** a 0.25 µm mesh covering the suspended film in the centred hole, the surrounding holey SiNₓ membrane, and an elliptical Gaussian beam (5.2 × 3.7 µm, from the exposure metadata).
- **Material properties:** SiNₓ conductivity and heat capacity depend on temperature. Literature values are used for SiNₓ, graphene and MoSe₂ (sources in the write-up).
- **One fitted parameter:** η, the fraction of reported power that reaches the sample. It is fitted to the four in-range Figure S10 EELS points (77 K mount). The two hotter points are held out as a test.
- **Absorptance:** constant, 6% for MoSe₂.

## Built-in checks

| Check | Result |
|---|---|
| 0 mW keeps the film at 298 K | Pass |
| Slope at 9.2 mW against the published ~17 K/mW | 15.4 K/mW (pass, within 15%) |
| Held-out 23.5 and 27.5 mW points | Underpredicted by 101 and 133 K (fail, discussed in the write-up) |

The fit gives η = 0.098, so η·A is about 0.59% of the reported power.

## Main results (9.2 mW, 298 K start, hole-mean temperature at end of pulse)

| Case | End of pulse | Range |
|---|---|---|
| S1 graphene, 10 ms | 366 K | 349–383 K |
| S2 MoSe₂, 10 ms | 469 K | 426–512 K |
| S2 MoSe₂, 300 µs | 408 K | 381–436 K |

- Ranges are ±25% of the modelled rise, covering the η values that keep the S10 misfit below about 40 K.
- The 300 µs pulse is always about 36% cooler (in rise) than the 10 ms pulse. This ratio is robust even though absolute temperatures are not.
- The centre-to-rim difference at the end of the pulse is about 48 K on MoSe₂ and 2 K on graphene.
- Both pulses are still heating when they end, and cool to ambient well before the next pulse at 0.5 Hz.
- The graphene range is not constrained by S10, so the true range is wider.

## Movie analysis (frame 80, 9.2 mW)

Drift is tracked, the scale is calibrated on the lattice, and an FFT spot index is computed for 3 nm tiles. The ordered (0.28 nm) tile area is 9% on graphene and 10% on MoSe₂ at 9.2 mW, against about 2% as-deposited. It rises to 53% (graphene, 16.3 mW) and 56% (MoSe₂, 14.5 mW).

## Main caveats

- Absorbed power is the dominant uncertainty. The fit implies about 0.6% of the reported power is absorbed.
- S10 was measured on bare MoSe₂ at a 77 K mount. Absorptance and grid conductance may differ at 298 K and with the precursor.
- The model underpredicts the S10 data above about 23 mW, so temperatures above about 550 K are lower bounds.
- Graphene absorptance and conductivity are not constrained by S10.

## Proposed next experiment

Test equal-peak-temperature pulses on MoSe₂ at different pulse widths, with in-situ EELS thermometry, to separate crystallisation and Se-loss activation energies. The write-up gives the protocol and the equal-peak powers (for example 10.5 mW at 3 ms, 12.1 mW at 1 ms, 14.4 mW at 300 µs).

## Repository contents

| File | Description |
|---|---|
| `Hackathon_inSituLaserSim.ipynb` | The full model, checks, figures and movie analysis |
| `2026 Microscopy Hackathon Write-up - Challenge 2-09.docx.pdf` | Two-page write-up plus sources |
| `hackathon_video_slides_utk_pdf.pptx.pdf` | Slides for the submission video |
| `laser_model_v13_explorer.html` | Interactive model explorer |
| `movie-frame-pulse-map.csv` | Movie frame to laser power/pulse map |
| `nn1c00571_si_002.mp4`, `nn1c00571_si_003.mp4` | Supporting-information movies from the ACS Nano paper |

## Key sources

1. C. Liu et al., ACS Nano 15, 8638 (2021), incl. SI Note S1, Figs. S4, S5, S10, Movies S1–S2.
2. S. Tongay et al., Nano Lett. 12, 5576 (2012).
3. Y. Wu et al., Microsc. Microanal. 24, 647 (2018) (beam-radius reference).
