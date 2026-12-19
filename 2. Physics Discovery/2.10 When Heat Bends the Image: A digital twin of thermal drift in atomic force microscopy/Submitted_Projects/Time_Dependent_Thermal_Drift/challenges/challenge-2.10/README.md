<!-- triad-nav -->
[🏠 AFM TRIAD home](../../README.md) · [All projects](../README.md) · **2.10 SIMULATE** · [1.12 ASSESS](../challenge-1.12/README.md) · [1.14 RECONSTRUCT](../challenge-1.14/README.md)

# Challenge 2.10 — When Heat Bends the Image: A Digital Twin of Thermal Drift in AFM

**Official challenge 2.10:** *When Heat Bends the Image: A Digital Twin of Thermal Drift in Atomic Force Microscopy* (Denis Alikin, University of Aveiro) · Microscopy Hackathon 3.
**Project:** Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy (module **SIMULATE** in AFM TRIAD).
**Status:** implemented, tested (27 tests) and scientifically evaluated **within synthetic scope only**. All model parameters are **illustrative assumptions**; no experimental calibration is claimed.

> **Project materials:** [Poster PDF](../../poster/TRIAD-Challenge-2.10-A0.pdf) · [Poster PNG](../../poster/TRIAD-Challenge-2.10-A0.png) · [2-page summary](../../docs/project-summaries/AFM-TRIAD-Challenge-2.10-Project-Summary.pdf) · [Figures](figures/) · [Notebook](notebooks/walkthrough.ipynb) · [Code](src/) · [Docs](docs/)

![Challenge 2.10 results showcase](../../presentation/figures/showcase_2_10_thermal_drift.png)

## 1. Scientific problem

During an AFM scan the tip–sample separation drifts as the stage, sample holder, scanner and ambient enclosure respond to a temperature programme at different rates. A surface feature can therefore appear displaced or changed in apparent height even when the specimen is stable. A prescribed stage temperature is not the same as the internal temperature of the sample or scanner.

**Objective.** Build a transparent, runnable model that links a programmed stage-temperature schedule to internal thermal states, time-dependent X/Y/Z drift and distortion of one timed raster scan, and quantify how heating rate, hold duration and an unseen programme change the result.

## Project materials (Challenge 2.10)

| Deliverable | Link |
|---|---|
| A0 poster | [PDF](../../poster/TRIAD-Challenge-2.10-A0.pdf) · [PNG](../../poster/TRIAD-Challenge-2.10-A0.png) |
| 2-page project summary | [PDF](../../docs/project-summaries/AFM-TRIAD-Challenge-2.10-Project-Summary.pdf) · [source](submission/PROJECT_SUMMARY.md) |
| Scientific contribution | [docs/SCIENTIFIC-CONTRIBUTION.md](docs/SCIENTIFIC-CONTRIBUTION.md) |
| Figure gallery | [figures/](figures/) |

## 2. Proposed solution

A four-node coupled thermal RC network (stage, holder, scanner, ambient) is integrated analytically with matrix exponentials for piecewise-linear programmes. Nodal excess temperatures drive linear effective thermomechanics and relative displacement **d(t) = u_surface − u_tip** in X, Y and Z. Four virtual sample-holder sensors add stationary AR(1) readout noise. A deterministic 256×256 synthetic surface is sampled at pixel-centre timestamps during a trace-only raster scan: `z_dist(x,y) = z_ref(x − dx(t), y − dy(t)) + dz(t)`.

![Challenge 2.10 methodology](../../presentation/figures/methodology_2_10.png)

## 3. Representative actual results (synthetic)

- **Nominal programme** (25→37 °C at 3 °C/min, 300 s hold, cool at 3 °C/min; scan 110.0–242.1 s): peak drift **|dx| = 0.214 µm, |dy| = 0.164 µm, |dz| = 166.99 nm**. The scan is distorted with **RMSE 74.68 nm** and mean bias **+70.89 nm**; phase-correlation shift is (+4.90, +3.23) px for a mean applied shift of (+5.57, +4.19) px.
- **Continued drift on a flat plateau:** between 240 and 540 s the programmed stage temperature is constant at 37 °C, yet the holder warms 30.52→34.84 °C and vertical drift increases **+56.81 nm** (110.15→166.96 nm). Lateral drift also grows: Δx = +0.0674 µm, Δy = +0.0543 µm.
- **Held-out programme** (25→40 °C at 5 °C/min, 360 s hold; never used for tuning): peak |dx| = 0.2695 µm, |dy| = 0.2069 µm, |dz| = 210.20 nm; hold Δz = +88.55 nm; image RMSE 138.67 nm.
- **Mechanism:** the four time constants span 7.73 s to 495 s, so fast nodes (scanner) follow the programme while slow nodes (holder, ambient) keep evolving. The key physical result is that drift continues while the programmed temperature is already flat.

![Challenge 2.10 thermal states and drift](../../presentation/figures/showcase_2_10_thermal_drift.png)

*Figure: (a–c) reference, distorted and difference maps on identical height scales; (d) internal thermal states; (e) X/Y/Z drift over time; (f) vertical drift on the 300 s hold. Synthetic data, illustrative uncalibrated parameters.*

## 4. Additional scientific results

Nine scientific figures (PNG/TIFF 600 dpi, PDF, SVG) are in [`figures/`](figures/) with source data in [`results/figure_data/`](results/figure_data/): thermal states, virtual sensor readings, drift, single-scan maps, heating-rate and hold-duration sweeps, the held-out programme and validation checks. Example queries supported by the result tables:

| Question | Result | Source |
|---|---|---|
| How much does a faster heating rate change hold drift? | 1.5→6 °C/min raises hold Δz from 31.6 to 85.3 nm | `results/sweep_heating_rate_metrics.csv`, `figures/fig06_parameter_sweeps.png` |
| How does a longer hold affect drift? | 60→600 s hold raises hold Δz from 25.8 to 60.6 nm and peak |dz| from 139.6 to 170.7 nm | `results/sweep_hold_duration_metrics.csv` |
| Do virtual sensors see all internal states? | Four noisy holder readings are weighted mixtures of nodes; observability is limited | `figures/fig03_virtual_sensor_readings.png` |

## 5. Validation

- **27 automated tests passed** (`python -m pytest tests -q`, final log 27 passed in 18.95 s).
- **Numerical cross-check:** matrix-exponential propagation vs independent DOP853 ODE integration gives max |ΔT| = 1.84 × 10^-9 °C and max |Δz| = 1.63 × 10^-8 nm; output-step invariance max |Δz| = 3.57 × 10^-12 nm; zero excitation gives exactly zero drift.
- **Injected-shift recovery:** known (+3.50, −2.00) px and +18.00 nm recovered within tolerance; long-time equilibrium residual 2.22 × 10^-6 °C.
- **Held-out separation:** programme JSONs, schedules and scan configs are separate inputs; the held-out programme is evaluated only after the model is frozen.
- **Visible in the poster and presentation:** the synthetic label appears on every results figure, table, poster and slide.

## 6. Reproduction

```powershell
cd challenges\challenge-2.10
..\..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\..\.venv\Scripts\python.exe run.py --all
..\..\.venv\Scripts\python.exe -m pytest tests -o addopts="" -q
..\..\.venv\Scripts\python.exe scripts\generate_figures.py
```

Inputs: [`configs/model.json`](configs/model.json), [`configs/programmes/nominal.json`](configs/programmes/nominal.json), [`configs/programmes/heldout.json`](configs/programmes/heldout.json), [`configs/scan.json`](configs/scan.json). Source: [`src/thermal_drift/`](src/thermal_drift/). Entry point: [`run.py`](run.py). No external dataset is required.

## 7. Limitations and assumptions

- Synthetic digital twin with **illustrative, uncalibrated parameters**; not fitted to experimental AFM drift measurements.
- Linear RC network and linear effective thermomechanics; no temperature-dependent material properties, no hysteresis or creep.
- Deterministic synthetic surface; no real specimen or fluid cell.
- Trace-only raster timing without scanner feedback-loop dynamics, Z-feedback, or tip–sample interaction changes; the 160×160 in-app preview differs from the standalone 256×256 scan.
- Simulated virtual sensors contain stationary AR(1) additive readout noise only; they are not an experimental sensor validation.
- Fast-scan image RMSE is not a universal ranking of heating rates because the internal state at scan start changes with the programme.

## 8. Poster, presentation and technical documents

- **A1 landscape poster:** [`AFM-Thermal-Drift-2.10-A1.pdf`](../../presentation/posters/AFM-Thermal-Drift-2.10-A1.pdf) · [PNG preview](../../presentation/posters/AFM-Thermal-Drift-2.10-A1_preview.png)
- **Integrated poster and presentation:** [`presentation/PRESENTATION-INDEX.md`](../../presentation/PRESENTATION-INDEX.md) · [PPTX](../../presentation/AFM-TRIAD-Presentation.pptx) · [PDF](../../presentation/AFM-TRIAD-Presentation.pdf)
- **Methodology:** [`docs/01_methodology.md`](docs/01_methodology.md) · **Assumptions/limitations:** [`docs/02_assumptions_and_limitations.md`](docs/02_assumptions_and_limitations.md) · **Requirements mapping:**  · **Validation report:** [`docs/04_validation_report.md`](docs/04_validation_report.md) · **Reproducibility:** [`docs/05_reproducibility.md`](docs/05_reproducibility.md)
- **Executed notebook:** [`notebooks/walkthrough.ipynb`](notebooks/walkthrough.ipynb)
- **Reproducible figure source:** [`presentation/source/make_figures.py`](../../presentation/source/make_figures.py) writes the new showcase, methodology diagram and annotated values JSON.

## 9. References and acknowledgments

Denis Alikin (University of Aveiro), *Challenge 2.10: When Heat Bends the Image: A Digital Twin of Thermal Drift in Atomic Force Microscopy*, Microscopy Hackathon 3 (2026). Official challenge repository: KalininGroup/2026_ML_for_Microscopy (MIT repository). With thanks to the hackathon organisers, challenge proposer and open-source scientific Python contributors.

---
[🏠 AFM TRIAD home](../../README.md) · [All projects](../README.md) · **2.10 SIMULATE** · [1.12 ASSESS](../challenge-1.12/README.md) · [1.14 RECONSTRUCT](../challenge-1.14/README.md)
