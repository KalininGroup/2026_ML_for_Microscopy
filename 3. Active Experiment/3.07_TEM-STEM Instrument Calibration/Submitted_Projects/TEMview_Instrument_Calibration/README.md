# TEM-view hackathon 2026 · Challenge 1: Twin vs. reality

**Team:** V.J. Benavides (Vicente Benavides)  
**Simulator:** TEM-view commit 54f8bba11a448ea0872020695580ede2923d27b8 (TEMVIEW_COMMIT) with the kit's patch 0001

## Files in this repository

| File | Content |
|---|---|
| `TEMview_Challenge1_TwinVsReality.zip` | all code, results, notebook, verification scripts and the full README (unzip and read `README.md`) |

## Results

**Track A, mystery-A** (`challenge1/mystery-A.profile.json` in the zip): all 11 parameters estimated by a whole-image Poisson likelihood fit with the twin as forward model. CsUnc 2.3269 mm, magCal 0.9688, camLCal 1.047, ellip 0.0339 at 24.1°, sourceSize 0.8623 Å, scanAspect 1.0395, scanShear −0.686°, convTEM 0.1054 mrad, Cc 1.627 mm, dE 0.70 eV.

**Evaluated against known values:** blind closed loop on 6 hidden instruments, mean score 87.0 (first, feature-based method 65.9). Nine of eleven parameters score 97–100; convTEM 78.7 (noise-limited); Cc 45.3 and dE 40.8, because they enter the images only through the focal spread (38.83 Å for mystery-A) and are degenerate. Expected mystery-A score about 89–99, most likely about 93. With a zero-loss EELS spectrum plus one 200 kV Au focal series, Cc and dE score 94.5 and 95.8 on 40 hidden instruments (images only 39.0 and 28.4).

**Track B, real data** (Zenodo 3476745, LSMO/LaFeO3/SrTiO3(111), JEOL ARM200CF, 200 kV): calibration on the SrTiO3 substrate gives magCal 1.0023, scanAspect 1.0023, scanShear −0.23°, physical source 0.76 ± 0.05 Å. Reproducible discrepancies: (1) the twin's STEM columns are too wide (σ 0.388 vs 0.309 Å from abTEM multislice), (2) column width has no thickness dependence, (3) perovskites are ideal cubic cells without octahedral tilts or A-site displacements. Second dataset: 80 kV graphene 4D-STEM focal spread 27 ± 1 Å (tentative).

## Reproduce

Unzip, clone the hackathon repository and TEM-view at commit 54f8bba, then run once `python tools/set_paths.py --hackathon <path> --temview <path> --trackb <data path>`. Each result's command is listed in the zip's `README.md`. Needs Python 3.10+, numpy, scipy, h5py, Node.js 20+ (abTEM 1.1 for multislice).
