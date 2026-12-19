# Find it, measure it: register first, then let each channel say what it can

**Microscopy Hackathon 3, challenge 1.22** (Quantum Design, *Find It, Measure It: AI-Guided Correlative Microscopy*).
Solo student entry by Sakibul Islam Sazzad, University of Central Florida, Department of Electrical and Computer Engineering.

- 2-page summary: https://docs.google.com/document/d/1bxUokwp6pMOVNwYgHvLnfPkUW4Gr6dioGzAAL0LeDPM/edit?usp=sharing
- Video (about 1 minute): https://drive.google.com/file/d/1kQ478gTgGBuIhbL4jQdDAildK4h7yu7_/view?usp=sharing (also in `video/`)

The FusionScope combines SE, four-quadrant BSD, EDS and AFM in one instrument. This entry builds one workflow,
applies it to the brass, PS/LDPE polymer and Nb₃Sn wire packages, and answers the four tasks. The main lesson came
first: **every cross-modal comparison was wrong until the channels were re-registered from the data.** The stored
coordinates placed AFM, FIRE and EDS several micrometres away from where the image content says they are.

## 1. Registration from the data (all three samples)

| Sample | Pair | Correction | Agreement, stored → corrected |
|---|---|---|---|
| Brass | AFM onto SEM/BSD (gradient-magnitude cross-correlation, independent of detector orientation) | (−30, +84) px = 0.8, 2.3 µm | BSD shape-from-shading height vs AFM: r = 0.14 → **0.92** |
| Brass | EDS onto SEM (total X-ray counts drop in low ground: they trace the relief) | 4.0, 2.2 µm against the supplied on-grid map | counts vs relief: r = −0.14 → **0.88** |
| Polymer | FIRE/AFM onto BSD (soft droplets = dark BSD disks), full-field search at the stored scale | 4.0, 2.9 µm | log stiffness vs BSD: r = 0.02 → **0.72** (peak 18 σ) |
| Wire | 20 µm AFM inside the 60 µm SE/EDS field (raised filaments = Nb-rich) | found at (295, 293) px; nominal x was 403 px | height vs Nb: r = 0.68 (7 σ) |

Two data issues turned up along the way. In the wire package, the "60 µm" AFM export holds the same image as the
20 µm scan (r = 0.95), so the 20 µm field is the only AFM there. The supplied brass Cu/Zn maps "on the SEM grid"
use a placement that matches neither the stored scan extents nor the image content.

## 2. Task 1, explain the contrast

- **Brass, BSD.** Cu (Z = 29) and Zn (Z = 30) are neighbours, so the two brass phases have almost the same mean Z.
  The BSD sum is explained by relief, not by the phases. In a regression on standardised, registered maps the
  relief-slope coefficient is −0.81 and the EDS K-line Cu-fraction coefficient −0.07 (R² = 0.68). The phases (two bands) are
  seen only in EDS.
- **Brass, the pit.** The elongated "inclusion" is a 0.3 µm deep, 3.9 µm² pit in AFM and BSD height. In EDS it
  is a count deficit. The soft L lines drop by 20–23 % (Cu L 0.80, Zn L 0.77 of the surroundings), while Cu Kα is
  unchanged (1.00): the walls absorb soft X-rays. The contrast is topographic shadowing, not chemistry, so the
  composition maps use **K lines**.
- **Polymer.** EDS sees the silicon substrate (8000 Si-K counts per pixel against 2 C-K counts) and gives no
  domain contrast (C, O, Si differences within 0.5 σ). In BSD, the dark round disks are the compliant phase: 80 %
  of them are soft in FIRE (stiffness 0.33× and adhesion 0.63× the matrix, 18 nm raised). This fits LDPE
  droplets in PS: LDPE is less dense, so it scatters less. Bright disks are mechanically the same as the matrix
  (0 of 25 compliant). Strong quadrant asymmetry marks raised particles (64 nm), mostly compliant too.
- **Wire.** The stored "Ta" map correlates with Nb and Sn (r ≈ 0.41). However, the supplement spectrum cube
  shows no resolvable 1.71 keV Ta M peak in the filament core (0.02 net counts per pixel, centroid 1733 eV),
  while the Cu stabilizer and the mount show the Si K peak at 1740 eV. The Ta map is not supported by the
  spectra; the Si/Ta overlap needs a K/L-line check.

## 3. Task 2, surface geometry from the four BSD quadrants

The normalised quadrant differences (E−W)/sum and (N−S)/sum are linear in the surface slopes. A 2 × 2
calibration against AFM slopes, integrated by Frankot–Chellappa, gives height with r = 0.76 against AFM
(0.60–0.80 when calibrated on one half and tested on the other). The saved FusionScope shape-from-shading
reconstruction does better: r = **0.92** after re-registration, scale 0.63 µm per unit, residual 13.6 nm rms.
Without the pit, my reconstruction reaches r = 0.26 and the saved one 0.72. Large relief (the pit, raised
particles) is recovered reliably; fine scratch relief is not.

## 4. Task 3, find features and recommend measurements

Query: *"Find Cu-rich regions with notable surface relief and recommend where to measure roughness."* For each
4 µm window, the score is P(Cu-rich) × Rq. P(Cu-rich) is the EDS K-line count ratio with its binomial
uncertainty; only 2.6 % of the field is uncertain (0.2 < p < 0.8). Rq comes from the calibrated
shape-from-shading relief, ± its residual against AFM. Each recommendation lists the channels behind it and says
whether the existing AFM already covers it (`results/brass_features.json`):

1. Pit window, p = 0.98, Rq 83 ± 2 nm: AFM 4 µm scan, partly overlapping the existing field.
2. p = 0.99, Rq 35 ± 2 nm, scratched: already inside the AFM field, so read it from the existing scan.
3. p = 1.00, Rq 11 ± 2 nm: new AFM scan.
4. and 5. Smoother Cu-rich windows (Rq 5–6 nm) as reference areas.

Where the phase is uncertain, the plan recommends EDS point spectra with K lines across the band boundary.

## 5. Task 4, transfer across samples

The same steps (register on the shared physics, classify, rank windows with an uncertainty, say what to
measure) carry over with different evidence:
- **Polymer:** the query is "compliant domains outside the mapped area". The BSD class-to-compliance rate,
  learned inside the FIRE field, ranks 5 µm windows outside it for the next FIRE map (expected 7.6 ± 1.4
  compliant domains in the top window).
- **Wire:** the 60 µm EDS phases are filament core 49 %, interface 20 % and Cu 31 %. In AFM the filaments stand
  140 nm above the Cu (bootstrap 95 % range 133–154 nm), the relief left by polishing a hard phase in a soft
  matrix. In the 700 µm overview, 683 subelements have a median Sn/Nb ratio of 1.02 (robust sd 0.18), with no
  radial trend (r = 0.06). The plan sends a 60 µm SE/EDS + AFM measurement to the three most Sn-poor (z down to
  −3.3) and two most Sn-rich subelements, and EDS line scans across the Nb barrier ring.
- **Confidence by scale:** at 700 µm (0.7 µm pixels) only subelement averages are reliable. At 60 µm, phases
  are resolved; at 20 µm, AFM resolves the relief within a subelement.

![Brass](figures/fig1_brass.png)
![Polymer](figures/fig2_polymer.png)
![Wire](figures/fig3_wire.png)

## Files

| Script | What it does |
|---|---|
| `s01_brass_geometry.py` | BSD quadrant slopes, AFM re-registration, height reconstruction, comparison with the saved reconstruction and AFM, contrast regression |
| `s02_brass_features.py` | EDS K-line phases with uncertainty, EDS re-registration from count shadowing, pit analysis, scratches, query ranking and measurement plan |
| `s03_polymer.py` | FIRE re-registration, BSD feature survey, BSD class vs FIRE compliance, EDS check, FIRE plan |
| `s04_wire.py` | EDS phases at 60 µm, AFM placement and relief by phase, Ta map check, 700 µm subelement ranking, Ta/Si 1.7 keV check in the supplement cube |
| `s05_figures.py` | The three figures |
| `notebook.ipynb` | All steps with outputs |
| `results/*.json` | Every number quoted here |

```bash
pip install numpy scipy scikit-image scikit-learn tifffile matplotlib
# unzip the four Quantum Design packages into raw/ (they are not redistributed here)
python s01_brass_geometry.py && python s02_brass_features.py && python s03_polymer.py
python s04_wire.py && python s05_figures.py
```

## Limits

- EDS values are count ratios, not calibrated concentrations. "Cu-rich" means a higher Cu-K / (Cu-K + Zn-K)
  ratio (0.69 against 0.62).
- FIRE stiffness is uncalibrated (the package says so), so only ratios to the matrix are used.
- The re-registrations are rigid shifts at the stored scale; rotation and scan distortion are not fitted.
- My quadrant-based height does not reach the vendor reconstruction; the recommendations use the vendor one,
  checked against AFM.

All work was done during the official hackathon window (December 15–17, 2026).
