# FusionScope Hackathon Dataset

**Status:** internal review draft for the Machine Learning for Microscopy Hackathon.

The challenge focuses on the currently shipping FusionScope base workflow: AFM topography, SEM secondary-electron imaging, and EDS composition. Three independent sample folders keep each material’s data and scan metadata together.

## Data layout

- `data/Brass/` — two-phase brass alloy exports, EDS maps/spectra, SEM/AFM data, and optional experimental BSD channels.
- `data/Polymer/` — phase-separated polymer exports, EDS spectral cube, AFM/SE data, plus optional exploratory FIRE and BSD channels.
- `data/Superconducting_Wire/` — Nb₃Sn wire SE/AFM/EDS exports at 20, 60, and 700 µm scan sizes, with per-channel JSON sidecars. The 700 µm overview includes C, N, O, Al, Si, Cu, Nb, and Sn maps; the finer field includes Cu, Nb, Sn, and Ta maps.
- Each sample folder has a `native_experiment/` folder with its original `.fsexp` container(s). These full experiment files are optional companions; the TIFF/NumPy exports and JSON sidecars are the standard participant data.
- `FusionScope_Hackathon_Starter.ipynb` — Python quick-start for open-format images and spectra.
- `metadata/package_qc.json` — package scope and review notes.
- `SHA256SUMS.txt` — integrity hashes for package files.

## Opening `.fsexp` files

Gwyddion 2.71 or newer can read FusionScope `.fsexp` files. Use the open-format TIFF/JSON exports for workflows that do not require the full experiment container. Gwyddion metadata import can vary by channel and field.

## Wire-data and performance-specification boundary

The wire set contains microscopy images and EDS elemental maps only. No mean critical-current-versus-field curves, transport-current results, or superconducting performance tables are included. The source presentation contains general application context but no performance values in its slide text and is not included.

## Interpretation limits

- **Registration:** saved scan coordinates and correlation flags are included in the sidecars. They help place scans but do not independently certify pixelwise registration.
- **BSD availability:** BSD data in the brass and polymer folders are experimental review material; BSD is not commercially available and is not the primary product demonstration.
- **FIRE calibration:** polymer FIRE stiffness and adhesion maps are exploratory outputs because stored deflection sensitivity is uncalibrated. They are not validated modulus or absolute force labels.
- **EDS:** element maps are recorded signal values, not calibrated concentrations. The polymer EDS contrast is weak/noisy. Wire exports do not include a full spectral cube.
- **Height maps:** saved method and units are documented in sidecars; treat reconstructed topography as comparative data, not certified height standards.

This is an internal review package, not a public release.
