# Figures — Challenge 2.10 (team MTC)

**Project:** Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy  
**Official challenge:** 2.10 “When Heat Bends the Image: A Digital Twin of Thermal Drift in Atomic Force Microscopy” (Denis Alikin, University of Aveiro)  
**Scope:** all figures show **synthetic digital-twin outputs with illustrative assumed parameters** (or a clearly labelled methodology schematic). **No experimental calibration; no measured AFM data.** All numerical values come from executed code; see `results/` and `results/figure_data/`.

---

## Deliverable figures

Each figure is present in **all four formats**: `.png` (600 dpi), `.tiff` (600 dpi, LZW), `.pdf` (vector text + 600-dpi raster panels where present), `.svg` (vector text preserved). All 36 files are listed with SHA-256 checksums and sizes in [`FIGURE-MANIFEST.csv`](FIGURE-MANIFEST.csv).

| ID | Files | Content | Plot-ready source data (`results/figure_data/`) |
| --- | --- | --- | --- |
| `fig01_methodology_diagram` | `.png .tiff .pdf .svg` | Methodology flow diagram drawn in matplotlib, explicitly labelled schematic (not data, not AI imagery) | `fig01_methodology_source.json` |
| `fig02_temperature_programme_internal_states` | `.png .tiff .pdf .svg` | Nominal programme and four internal node temperatures; hold-phase zoom | `fig02_thermal_timeseries.csv` |
| `fig03_virtual_sensor_readings` | `.png .tiff .pdf .svg` | Four virtual sample-holder sensors (noisy readings vs noise-free model) and AR(1) noise model | `fig03_virtual_sensors.csv` |
| `fig04_xyz_displacement` | `.png .tiff .pdf .svg` | x, y (µm) and z (nm) drift vs time with hold/scan shading and actual peak/hold annotations | `fig04_xyz_displacement.csv`, `fig04_xyz_meta.json` |
| `fig05_reference_vs_distorted_maps` | `.png .tiff .pdf .svg` | Nominal 256×256 reference, distorted, difference maps, zoom pair and reference-contour overlay | `fig05_nominal_maps.csv`, `fig05_nominal_scan_meta.json` |
| `fig06_parameter_sweeps` | `.png .tiff .pdf .svg` | Heating-rate and hold-duration sweeps: drift curves, image RMSE, recovered vs applied lateral shift | `fig06_sweep_curves.csv`, `fig06_sweep_metrics.csv`, `fig06_sweep_meta.json` |
| `fig07_heldout_programme_evaluation` | `.png .tiff .pdf .svg` | Held-out programme thermal states, x/y/z drift, reference/distorted/difference maps | `fig07_heldout_timeseries.csv`, `fig07_heldout_maps.csv`, `fig07_heldout_scan_meta.json` |
| `fig08_plateau_continued_drift` | `.png .tiff .pdf .svg` | Hold-phase evidence: flat programme, rising internal nodes, displacement changes and drift rates | `fig08_plateau_hold_timeseries.csv`, `fig08_plateau_meta.json` |
| `fig09_model_validation_and_limitations` | `.png .tiff .pdf .svg` | DOP853 cross-check error series, injection recovery overlay, residual/tolerance checks, explicit limitations | `fig09_validation_source.json`, `fig09_validation_error_series.csv`, `fig09_injection_zoom_map.csv` |

**Quick viewing previews (max 1600 px, derived from actual exported PNGs; audit only, not deliverables):** `results/figure_previews/<figure_id>_preview.png`.

---

## Audit and reproducibility documents in this folder

| File | Purpose |
| --- | --- |
| [`FIGURE-MANIFEST.csv`](FIGURE-MANIFEST.csv) | 36-row manifest: figure id, file, format, DPI/vector note, description, source data, script, dataset provenance, SHA-256, size, pixel dimensions |
| [`FIGURE_CAPTIONS.md`](FIGURE_CAPTIONS.md) | Publication-quality captions with actual numbers, units, sign conventions, scope and source data |
| [`DATA-DICTIONARY.md`](DATA-DICTIONARY.md) | Column/unit/definition dictionary for all result and figure source files |
| [`FIGURE-DESIGN-STANDARD.md`](FIGURE-DESIGN-STANDARD.md) | Typography, frames, palette, units, scale bars, export/verification rules |
| [`PROVENANCE_MAP.csv`](PROVENANCE_MAP.csv) | Figure → files → source data → configs/programmes → code → result tables |
| [`FIGURE-VALIDATION-REPORT.md`](FIGURE-VALIDATION-REPORT.md) | Programmatic DPI/format/vector checks, numerical consistency, unit checks, caption/provenance checks, actual visual-inspection record |
| [`VISUAL_INSPECTION_NOTES.json`](VISUAL_INSPECTION_NOTES.json) | Per-figure image-read inspection findings and final resolution status |

**Font:** Times New Roman Bold was found and used (regular `C:\Windows\Fonts\times.ttf`, bold `C:\Windows\Fonts\timesbd.ttf`; fallback not triggered). Recorded in `results/figure_font_status.json` and the validation report.

---

## Regenerate and verify

From `G:\michack-afm\challenge-2.10`:

```powershell
# Full pipeline (simulations -> results -> figure_data -> 4-format figures -> manifest/report)
& 'G:\michack-afm\.venv\Scripts\python.exe' run.py --all

# Regenerate figures + manifest + report from saved plot-ready data only
& 'G:\michack-afm\.venv\Scripts\python.exe' scripts\generate_figures.py

# Validate existing exported files without regenerating them
& 'G:\michack-afm\.venv\Scripts\python.exe' scripts\validate_figures.py
```

Rendering code: `src/thermal_drift/plotting.py`; data preparation: `src/thermal_drift/runner.py`; plotting style/standards above. PDF/SVG embed generation timestamps, so checksums for those formats may change across reruns; PNG/TIFF pixels and numerical data are deterministic from seeded configs.

---

## Status

- **IMPLEMENTED / TESTED / EVALUATED (synthetic scope):** all 9 figures generated from actual runs; 36 export files present.
- **Programmatic export checks:** PASS (PNG/TIFF 600 dpi; PDF/SVG vector text; Times New Roman mentions; see `results/figure_validation.json`).
- **Visual inspection:** completed with image-read tool on all 9 rendered figures; first-pass layout issues fixed and re-inspected; final record in `VISUAL_INSPECTION_NOTES.json` and `FIGURE-VALIDATION-REPORT.md` §6.
- **Not claimed:** experimental calibration, full AFM instrument twin, deep learning, video recording, official submission (human-only).
