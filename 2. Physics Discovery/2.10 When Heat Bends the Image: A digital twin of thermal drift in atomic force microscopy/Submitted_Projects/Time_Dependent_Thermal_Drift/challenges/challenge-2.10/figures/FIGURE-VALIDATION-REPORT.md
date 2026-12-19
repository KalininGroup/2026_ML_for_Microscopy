# Figure Validation Report — Challenge 2.10 (team MTC)

**Project:** Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy  
**Status of all figures:** synthetic digital-twin outputs / methodology schematic; illustrative parameters, no experimental calibration.  
**Report generated (UTC):** 2026-12-17T15:34:30+00:00  
**Overall programmatic export check:** PASS (9 figures × 4 formats = 36 files)

## 1. Typography and style check

- Preferred font: **Times New Roman**; selected family: **Times New Roman**; fallback used: **False**.
- Regular font path: `C:\Windows\Fonts\timesbd.ttf`; bold font path: `C:\Windows\Fonts\timesbd.ttf`.
- All figures use a white background, bold typography, four-sided plot frames for graph panels, consistent panel labels `(a)`, `(b)`, … and declared physical units/scale bars on maps.
- Raster map panels use `imshow(..., interpolation='nearest')`; line plots and diagrams are rendered at the target 600 dpi canvas rather than upscaled from a smaller raster.

## 2. Export resolution and format verification (programmatic)

Checks read each exported file after saving: PNG/TIFF via Pillow (actual embedded DPI metadata; TIFF XResolution/YResolution tags = 600 and ResolutionUnit = 2/inch), PDF via pypdf (page count, extracted text, embedded images), SVG via XML parsing (vector `<text>` elements, embedded `<image>` elements, font mention).

| Figure | PNG (px) | PNG dpi | TIFF (px) | TIFF tags | TIFF dpi | PDF pages / text chars / images | SVG text elems / image elems | Font mention (PDF/SVG) | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `fig01_methodology_diagram` | 7766×3948 | 599.9988×599.9988 | 7766×3948 | X=600, Y=600, unit=2, comp=5 | 600.0×600.0 | 1 / 2279 chars / 0 images | 59 text / 0 images | PDF=True, SVG=True | PASS |
| `fig02_temperature_programme_internal_states` | 4656×4441 | 599.9988×599.9988 | 4656×4441 | X=600, Y=600, unit=2, comp=5 | 600.0×600.0 | 1 / 598 chars / 0 images | 45 text / 0 images | PDF=True, SVG=True | PASS |
| `fig03_virtual_sensor_readings` | 4656×4386 | 599.9988×599.9988 | 4656×4386 | X=600, Y=600, unit=2, comp=5 | 600.0×600.0 | 1 / 614 chars / 0 images | 41 text / 0 images | PDF=True, SVG=True | PASS |
| `fig04_xyz_displacement` | 4531×5396 | 599.9988×599.9988 | 4531×5396 | X=600, Y=600, unit=2, comp=5 | 600.0×600.0 | 1 / 558 chars / 0 images | 42 text / 0 images | PDF=True, SVG=True | PASS |
| `fig05_reference_vs_distorted_maps` | 7112×5127 | 599.9988×599.9988 | 7112×5127 | X=600, Y=600, unit=2, comp=5 | 600.0×600.0 | 1 / 983 chars / 8 images | 132 text / 8 images | PDF=True, SVG=True | PASS |
| `fig06_parameter_sweeps` | 6815×4911 | 599.9988×599.9988 | 6815×4911 | X=600, Y=600, unit=2, comp=5 | 600.0×600.0 | 1 / 969 chars / 0 images | 104 text / 0 images | PDF=True, SVG=True | PASS |
| `fig07_heldout_programme_evaluation` | 7247×5035 | 599.9988×599.9988 | 7247×5035 | X=600, Y=600, unit=2, comp=5 | 600.0×600.0 | 1 / 1239 chars / 5 images | 148 text / 5 images | PDF=True, SVG=True | PASS |
| `fig08_plateau_continued_drift` | 7646×2678 | 599.9988×599.9988 | 7646×2678 | X=600, Y=600, unit=2, comp=5 | 600.0×600.0 | 1 / 804 chars / 0 images | 67 text / 0 images | PDF=True, SVG=True | PASS |
| `fig09_model_validation_and_limitations` | 7861×5010 | 599.9988×599.9988 | 7861×5010 | X=600, Y=600, unit=2, comp=5 | 600.0×600.0 | 1 / 2019 chars / 2 images | 111 text / 2 images | PDF=True, SVG=True | PASS |

Note: PNG `pHYs` stores integer pixels per metre (23622 px/m), so Pillow reports **599.9988×599.9988 dpi**, which is the standard quantization of the 600-dpi target (difference 0.0012 dpi). TIFF resolution tags report exactly **600.0×600.0 dpi** with unit = 2 (inch). For PDF and SVG the page/canvas contains vector text and axes; raster map panels are embedded at 600 dpi where applicable (PDF image counts include embedded colourbars). Line plots and the methodology diagram contain no embedded raster map panels.

## 3. Numerical consistency verification

- Matrix-exponential piecewise-linear propagation vs independent `scipy.integrate.solve_ivp` DOP853 (restarted at programme waypoints): max |ΔT| = 1.838e-09 °C, max |Δx| = 1.875e-10 µm, max |Δy| = 1.351e-10 µm, max |Δz| = 1.635e-08 nm (tolerance 1e-6 °C; pass = True).
- Output time-step invariance across 2, 1, 0.5, 0.25 s: worst |Δz| = 3.567e-12 nm (tolerance 1e-06 nm; pass = True).
- Known injection (+3.5 px x, −2.0 px y, +18.0 nm): recovered (3.709, -2.039) px and offset 18.000000 nm; errors (0.209, 0.039) px, 0.00e+00 nm within ±0.35 px / ±0.05 nm (pass = True).
- Zero-excitation programme: max |displacement| = 0.000e+00 (threshold 1e-12; pass = True).
- Long-time constant-temperature equilibrium: residual = 2.223e-06 °C at horizon 7426 s (threshold 1e-05 °C; pass = True).

## 4. Unit verification

- Time in seconds (s); temperature in °C; excess/node state in K (numerically equal to °C differences); x/y drift in µm; z drift in nm (z coefficient µm/K × 1000); drift rates per second; RSS roughness and map heights in nm; scan field in µm.
- Sign convention verified by unit tests and synthetic injection: `d = u_surface − u_tip`, `z_dist(x,y) = z_ref(x − dx, y − dy) + dz`; positive dx/dy shifts features toward +x/+y, positive dz raises apparent height.
- Unit and sign checks are implemented in `tests/test_thermal.py` and `tests/test_raster.py`, and numerical recovery is shown in figure 9.

## 5. Caption and provenance verification

- Every figure has all four formats listed in `figures/FIGURE-MANIFEST.csv` with SHA-256 checksum and size.
- Plot-ready source data exist for every figure in `results/figure_data/`; the mapping is in `FIGURE-MANIFEST.csv` and `figures/PROVENANCE_MAP.csv`.
- Publication captions in `figures/FIGURE_CAPTIONS.md` state: synthetic/illustrative scope, what is plotted, units, sign conventions, actual values where relevant, and limitations.
- All figure numbers come from executed code; no hand-entered result values are used for plotted data.

## 6. Visual inspection (image-read tool)

Inspection record source: `figures/VISUAL_INSPECTION_NOTES.json`. All nine final 600-dpi PNG exports in `figures/` were opened and inspected directly with the image-read tool, together with their downscaled previews in `results/figure_previews/` derived from those PNGs; inspections were repeated after layout fixes.

| Figure | Inspected | Findings | Resolution / status |
| --- | --- | --- | --- |
| `fig01_methodology_diagram` | YES | First pass: info-box text overflowed box boundaries and collided across lower boxes. Fixed by shortening lines and compacting typography. Final: five numbered boxes, arrows, lower model/sensor/scope boxes and footer all legible; schematic label explicit; no overlaps or clipping. | PASS after fix |
| `fig02_temperature_programme_internal_states` | YES | First pass: bottom-right note overlapped curves; hold-zoom note and equilibrium label collided with programmed/stage lines. Fixed by moving programme note to footer, adding headroom, repositioning equilibrium label and arrow annotation. Final: both panels clean, programmatic vs internal temperature lag clear, hold and scan shading visible. | PASS after fix |
| `fig03_virtual_sensor_readings` | YES | First pass: full-run note crossed curves; noise formula box covered programmed line in zoom. Fixed by moving full-run explanation to footer and noise box to lower-right empty area. Final: 4 sensors and noise-free model clearly distinguished, formula and noise-does-not-feedback note readable, no clipping. | PASS after fix |
| `fig04_xyz_displacement` | YES | Single pass clean: three stacked panels with four-sided frames, hold/scan shading, hold boundary markers, peak and hold-change annotations readable, sign-convention footer clear, no overlaps or clipping. | PASS |
| `fig05_reference_vs_distorted_maps` | YES | First pass: explanatory overlay box in panel (f) covered contours; zoom local-drift box sat on a feature. Fixed by removing verbose overlay box and moving local-drift box to lower-right of panel (e). Final: reference/distorted/difference maps share stated scales; zoom pair and cyan contour overlay clearly show lateral shift and raised apparent height; scale bars and annotations legible. | PASS after fix |
| `fig06_parameter_sweeps` | YES | First pass: bar-value labels overlapped in-panel legend in panels (b)/(d); 600 s curve partially hidden by legend in (c); peak labels near plot tops. Fixed by moving legends for (b)/(d) above axes, moving (c) legend to upper-left and adding y-headroom. Final: all value labels and curves visible, twin axes labelled, footer explains timing, no clipping. | PASS after fix |
| `fig07_heldout_programme_evaluation` | YES | First pass: annotation boxes overlapped drift curves; large whitespace separated rows. Fixed by adding y-headroom, shortening annotations and tightening layout. Final: six panels clean, maps share stated scale, metrics box readable, no overlaps or clipping. | PASS after fix |
| `fig08_plateau_continued_drift` | YES | First pass: panel (a) legend collided with bottom annotation and covered curves; quantitative box partly covered the flat programmed line. Fixed by removing in-panel box and legend, using direct right-margin labels for all five temperature traces plus dotted hold+20 s marker. Final: programmed flat line and rising internal states clear; displacement and rate panels clean; footer states 80.6% completion; no overlaps or clipping. | PASS after fix |
| `fig09_model_validation_and_limitations` | YES | First pass: limitations text overflowed the panel box and overlapped footer; output-step invariance bar was red due to an unaligned-probe resampling artefact in the validation check (0.00344 nm). Fixed validation probe to aligned common times (3.57e-12 nm), compacted limitations to seven single-line bullets with corrected spacing. Final: error series, injection overlay, residual/tolerance bars all green and left of tolerance line, limitations and status note fully inside box, no overlaps or clipping. | PASS after fix |

- **fig01_methodology_diagram:** Opened final fig01_methodology_diagram.png and preview. White background, bold Times New Roman, schematic clearly labelled 'Methodology diagram (schematic, not data)'; no text collisions.
- **fig02_temperature_programme_internal_states:** Opened final fig02_temperature_programme_internal_states.png and preview. Four-sided frames, bold labels/units, legends readable, no overlap of data and annotations.
- **fig03_virtual_sensor_readings:** Opened final fig03_virtual_sensor_readings.png and preview. Panel (a) legend lists sigma/rho; panel (b) zoom shows sensor offsets and noise; no overlaps.
- **fig04_xyz_displacement:** Opened final fig04_xyz_displacement.png and preview. x/y in um, z in nm, consistent colors; legends inside empty plot areas.
- **fig05_reference_vs_distorted_maps:** Opened final fig05_reference_vs_distorted_maps.png and preview. Nearest-neighbour map rendering confirmed, 1 um and 0.4 um scale bars visible, colorbars labelled, no text collision.
- **fig06_parameter_sweeps:** Opened final fig06_parameter_sweeps.png and preview. Sweep curves, RMSE bars and recovered vs mean-applied shift lines legible; 300/600 s identical-image nuance documented.
- **fig07_heldout_programme_evaluation:** Opened final fig07_heldout_programme_evaluation.png and preview. Held-out identity, hold/scan shading, reference/distorted/difference maps and scale bars verified.
- **fig08_plateau_continued_drift:** Opened final fig08_plateau_continued_drift.png and preview. Direct right-margin labels fully visible; hold-change legend in (b) and rate legend/annotation in (c) readable.
- **fig09_model_validation_and_limitations:** Opened final fig09_model_validation_and_limitations.png and preview. All 8 residual/tolerance rows pass; injection arrow/contours legible; limitations panel complete and explicit that validation is synthetic/numerical only.

## 7. Preview files for inspection

Downscaled previews derived from the actual exported PNGs are stored in `results/figure_previews/` for audit and discussion; they are not deliverables and are not part of the figure manifest.

