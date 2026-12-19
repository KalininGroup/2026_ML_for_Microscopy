# AFMTwin – Atomic Force Microscopy Digital Twin

A browser-based, physics-based AFM simulator inspired by the Bruker Dimension Icon, developed by the Near Surface Core at the Materials Characterization Facility (MCF), Georgia Institute of Technology.

## Overview

AFMTwin recreates the tapping-mode AFM workflow in air, allowing users to practise instrument setup, sample navigation, image acquisition and data analysis without access to physical equipment. It is designed for instrument training, teaching AFM physics and exploring how acquisition parameters affect image quality.

## Getting started

1. Download `AFMTwin.html` from this repository.
2. Open the file in a modern desktop web browser, such as Chrome or Edge.
3. Select **Guided Training** for step-by-step instructions or **Free Play** to explore independently.
4. Work through Setup, Sample Navigation, Scan and Analysis.

No Python installation, package manager, server or build step is required. JavaScript and WebAssembly support are required. The Georgia Tech logo is loaded from an external URL and may not appear offline; a text fallback is provided.

## Features

| Module | Capabilities |
| --- | --- |
| Setup | Simulated optical microscope, cantilever focusing, four alignment screws, photodiode SUM and deflection signals, probe selection and AutoTune resonance sweep. |
| Sample Navigation | Virtual sample stage, optical navigation, positioning, tip engagement and withdrawal. |
| Scan | Line-by-line trace and retrace acquisition, adjustable scan size, scan rate, amplitude setpoint and PI feedback gains; height, phase, amplitude and amplitude-error channels. |
| Analysis | Dataset archive, plane fitting, three-point levelling, row alignment, areal roughness (Sa and Sq), line profiles, measurement cursors and CSV/PNG export. |
| Training | Guided instructions and independent free-play mode. |

## Physics and numerical model

The simulation uses a driven, damped cantilever oscillator with nonlinear tip–sample interactions:

`m q̈ + c q̇ + kq = Fdrive cos(ωt) + Fts(d) + Fthermal(t)`

- Cantilever mass and damping are derived from stiffness, resonance frequency and quality factor.
- Tip–sample forces use a DMT-style model combining van der Waals attraction and elastic repulsion.
- Thermal fluctuations are represented using stochastic Langevin dynamics; detector noise, vibration and height-sensor noise are also modelled.
- Oscillation amplitude and phase are obtained through quadrature demodulation.
- A proportional–integral feedback controller adjusts the simulated Z position in response to amplitude error.
- A compiled WebAssembly mechanical loop performs cycle-resolved acquisition. The physical integration clock is separated from display playback.
- Raster velocity and pixel dwell depend on scan size, line rate and resolution. Acquired channels are calculated from the simulated response rather than simply displaying the underlying sample geometry.

The virtual calibration sample includes a 400 µm square patterned region on a 2 mm wafer, with 5 µm wide, 200 nm deep square recesses at 10 µm pitch.

## Data analysis and export

Acquired scans are archived during the session, including incomplete scans. Users can inspect trace and retrace data, select regions for roughness measurements, extract line profiles and apply height corrections without overwriting the original acquisition. Projects can be saved and reopened as JSON; selected data can be exported as CSV or PNG.

## Repository contents

| File | Purpose |
| --- | --- |
| `AFMTwin.html` | Complete runnable application, including HTML, CSS, JavaScript, embedded assets and WebAssembly. |
| `AFMTwin_Source.txt` | Identical source code in plain text for inspection in Notepad or another text editor. |
| `README.md` | Project documentation displayed automatically by GitHub. |

## Scientific references

- [Guzman et al. – dForce: a simulator for dynamic atomic force microscopy](https://doi.org/10.3762/bjnano.6.36)
- [Ruppert et al. – AFM demodulation methods](https://doi.org/10.3762/bjnano.8.142)
- [Gwyddion – Statistical analysis](https://gwyddion.net/documentation/user-guide-en/statistical-analysis.html)
- [Gwyddion – Levelling and background subtraction](https://gwyddion.net/documentation/user-guide-en/leveling-and-background.html)

## Scope and limitations

AFMTwin is an educational simulation, not instrument-control software or a replacement for supervised AFM training. Some optical properties, controller calibration constants, debris heights and protective limits are illustrative rather than experimentally measured Dimension Icon specifications. The full actuator transfer phase is not modelled, and numerical convergence depends on acquisition conditions and solver settings. Quantitative agreement with a physical instrument should be independently validated. Computational performance depends on browser and hardware capabilities.

## Attribution

Developed by the Near Surface Core, Materials Characterization Facility, Georgia Institute of Technology.

AFMTwin is an educational project inspired by the Bruker Dimension Icon. No manufacturer endorsement is claimed.

## License

A software license has not been specified in this distribution. Confirm the appropriate code, image and branding permissions before public distribution or reuse.
