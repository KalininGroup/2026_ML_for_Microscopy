# Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy

**Challenge 2.10** — “When Heat Bends the Image: A Digital Twin of Thermal Drift in Atomic Force Microscopy” (Denis Alikin, University of Aveiro)  
**Team:** MTC · **Project status:** implemented, tested and evaluated **within synthetic scope only**  
**Integrity:** illustrative assumed parameters; **no experimental calibration**, no measured dataset, no full instrument twin, no deep learning

---

## Background and question

In atomic force microscopy (AFM), a stable surface can appear to move and change height while the sample stage is heated, held, and cooled. Stage, sample/holder, scanner/cantilever environment and enclosure have different thermal masses and couplings, so they respond at different rates. The recorded pixel coordinates correspond to a changing tip–sample position: lateral drift shifts features, vertical drift changes apparent height, and parameter changes can produce shear, bending or apparent stretching within one raster scan.

**Question:** can a lightweight, physically interpretable coupled thermal–mechanical model reproduce the main features of thermal drift — especially drift that continues during a constant-temperature hold — and show how that drift distorts a timed AFM scan?

---

## Objective

Build a runnable, tested, documented digital twin that connects a prescribed stage-heating programme to: (i) four internal thermal states, (ii) readings of four virtual sample-holder temperature sensors, (iii) time-dependent x, y, z relative tip–sample displacement, and (iv) at least one distorted AFM height map from a timed raster scan over a synthetic reference surface. Evaluate a separate held-out programme and heating-rate / hold-duration sweeps, without claiming experimental calibration.

---

## Inputs (all synthetic)

- **Heating programmes (separate JSON from model):**
  - *Nominal:* 25 → 37 °C at 3 °C/min (0–240 s), hold 300 s (240–540 s), cool at 3 °C/min (540–780 s), settle to 1020 s.
  - *Held-out (never used for model setup/selection):* 25 → 40 °C at 5 °C/min (0–180 s), hold 360 s (180–540 s), cool at 2.5 °C/min (540–900 s), settle to 1080 s.
- **Model parameters (illustrative assumptions, not fitted):** four lumped nodes with heat capacities C = [18, 30, 2, 80] J/K (stage, holder, scanner/cantilever env., ambient enclosure), conductances 0.02–2.0 W/K, ambient 25 °C → time constants 7.73, 13.11, 108.23, 495.05 s. Effective thermomechanical coefficients B (µm/K): x [0.006, 0.095, −0.125, 0.020], y [0.004, 0.070, −0.090, 0.014], z [0.004, 0.020, −0.012, 0.002].
- **Virtual sensors (sample holder):** 4 channels = convex mixtures of node temperatures + stationary AR(1) zero-mean readout noise, σ = 0.025, 0.018, 0.030, 0.022 °C, ρ = 0.92, 0.88, 0.95, 0.90 (seeded). Noise enters readout only and does not feed back into thermal states or drift.
- **Reference surface (synthetic, deterministic):** 4×4 µm² region on an extended grid: curved terrace step 34 nm, hexagonal lattice patch (0.24 µm period, 9 nm amplitude), 14 Gaussian particles (28–76 nm), ridge 15 nm, weak ripples 2.2 nm, seeded band-limited roughness (RMS 1.1 nm). Nominal sampled range −5.85 to 108.50 nm (std 18.59 nm).
- **Timed raster (trace-only):** 256×256 px, 4×4 µm², pixel dwell 2 ms, flyback 4 ms, line time 0.516 s, total scan window 132.096 s. Pixel-centre timestamp `t_ij = t_start + i(256·0.002+0.004) + (j+0.5)·0.002`.

---

## Methodology

1. **Thermal RC network:** `C dθ/dt = −L θ + g_drive u(t) e_stage`, where `θ = T − 25 °C` (K) and `u(t) = T_prog(t) − 25 °C`. Since the input is continuous piecewise-linear between waypoints, propagation is computed exactly from a 6×6 augmented matrix exponential over each interval, giving multi-exponential thermal memory at low computational cost.
2. **Thermomechanical read-out:** instantaneous linear map `d(t) = B θ(t)`; x/y in µm, z in nm (×1000). Sign convention `d = u_surface − u_tip`: positive dx/dy shifts apparent features toward +x/+y; positive dz raises apparent topography.
3. **Virtual holder sensors:** convex node-weight mixtures with additive stationary AR(1) readout noise (`n_m = ρ n_{m−1} + σ√(1−ρ²) ε_m`), no feedback.
4. **Distorted scan:** `z_dist(x,y) = z_ref(x − dx(t_ij), y − dy(t_ij)) + dz(t_ij)`, sampled with cubic `RectBivariateSpline` from the extended reference grid. Scan starts at 110 s for nominal, 140 s for held-out, hold onset + 5 s for the heating-rate sweep (1.5/3.0/6.0 °C/min), and 330 s for the hold-duration sweep (60/180/300/600 s), each 3 °C/min at 37 °C.
5. **Metrics:** peak and mean displacement, displacement/rates at hold start, hold+10 s, hold+20 s and hold end; hold change; image RMSE, NRMSE_std, mean bias; Hann-windowed phase-correlation shift vs applied pixel-time mean drift.
6. **Validation:** zero excitation, long-time equilibrium, matrix exponential vs independent `solve_ivp` DOP853, output-step invariance, known uniform shift/offset injection, unit/sign and config-separation tests (27 pytest tests).

---

## Results (actual executed numbers, synthetic scope)

### 1. Nominal heat–hold–cool run (3 °C/min → 37 °C, hold 300 s; scan 110–242.1 s)

- **Peak drift:** |dx| = **0.2140 µm** at 444 s; |dy| = **0.1644 µm** at 451.5 s; |dz| = **166.99 nm** at 541.5 s.
- **During the 300 s flat plateau:** dz rises **110.15 → 166.96 nm (+56.81 nm)**; dx rises +0.1413 → +0.2087 µm (+0.0674 µm); dy rises +0.1068 → +0.1610 µm (+0.0543 µm).
- **Continued drift after stage is nearly settled:** at hold+20 s the stage node is 36.06 °C (92.2% of the 12 K programme step; 0.94 °C below 37 °C), yet rates remain dx/dt = +0.753 nm/s, dy/dt = +0.589 nm/s, dz/dt = **+0.455 nm/s** (hold start +0.643 nm/s; hold end +0.036 nm/s). Holder completes **80.6%** of its remaining rise to equilibrium (35.88 °C) during the hold; its temperature rises 30.52 → 34.84 °C. Lateral rates reverse sign inside the hold (+0.893 → −0.093 nm/s for dx/dt).
- **Nominal distorted scan:** mean applied drift (+0.0874, +0.0657) µm lateral and +71.48 nm vertical; image **RMSE 74.68 nm**, NRMSE_std 4.02, mean bias **+70.89 nm**; phase-correlation shift (+4.90, +3.23) px vs mean applied (+5.57, +4.19) px. Reference and distorted maps share a common height scale; difference map and zoom contour overlay show both lateral shift and vertical bias.

### 2. Held-out programme (5 °C/min → 40 °C, hold 360 s; scan 140–272.1 s)

- **Peak drift:** |dx| = **0.2695 µm** (403 s), |dy| = **0.2069 µm** (410.5 s), |dz| = **210.20 nm** (542 s).
- **Hold change:** dz +88.55 nm (121.62 → 210.17 nm); dx +0.1085 µm; dy +0.0871 µm; dz/dt at hold+20 s = **+0.688 nm/s**; holder completes 85.4% of its remaining rise.
- **Held-out scan:** mean applied (+0.1760, +0.1332) µm, +136.82 nm vertical; **RMSE 138.67 nm**, NRMSE_std 7.46, mean bias **+135.53 nm**, recovered shift (+10.38, +8.03) px vs mean applied (+11.22, +8.49) px.
- All model parameters were unchanged from the nominal configuration; the held-out file was never used to fit or select anything.

### 3. Parameter / programme sweeps

| Sweep | Condition | Hold Δdz (nm) | dz/dt at hold+10 s (nm/s) | Peak \|dz\| (nm) | Image RMSE (nm) | Recovered \|shift\| (px) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Heating rate (25→37 °C, 300 s hold; scan hold+5 s) | 1.5 °C/min | 31.60 | 0.284 | 168.75 | 151.4 | 16.0 |
| | 3.0 °C/min | 56.81 | 0.512 | 166.99 | 137.0 | 14.9 |
| | 6.0 °C/min | 85.33 | 0.771 | 165.08 | 121.3 | 12.2 |
| Hold duration (3 °C/min; scan at 330–462.1 s) | 60 s | 25.79 | 0.512 | 139.59 | 125.0 | 15.0 |
| | 180 s | 49.05 | 0.512 | 159.50 | 153.5 | 17.0 |
| | 300 s | 56.81 | 0.512 | 166.99 | 154.5 | 17.0 |
| | 600 s | 60.57 | 0.512 | 170.72 | 154.5 | 17.0 |

**Heating rate:** faster heating strongly increases the hold-phase drift rate (0.284 → 0.771 nm/s) and integrated hold drift (31.60 → 85.33 nm). Early-plateau image RMSE *decreases* (151.4 → 121.3 nm) because slower internal nodes lag further behind at the fixed scan start (hold + 5 s), so absolute displacement during that early scan is smaller — a timing-dependent nuance, not a contradiction. **Hold duration:** at a common scan window starting at 330 s, the 60 s hold is already cooling (RMSE 125.0 nm); 180 s is near the hold-to-cool transition; 300 s and 600 s are both in the same early-hold state during 330–462 s, so their scanned images are identical (negative-result nuance) even though later peak/hold drift differs (166.99 vs 170.72 nm; hold Δdz 56.81 vs 60.57 nm).

### 4. Numerical and imaging validation

| Check | Result | Tolerance | Pass |
| --- | ---: | ---: | :---: |
| expm piecewise-linear vs DOP853 (2041 times): max \|ΔT\| | 1.84e-9 °C | < 1e-6 °C | YES |
| Same: max \|Δz\| | 1.63e-8 nm | < 1e-3 nm | YES |
| Output-step invariance (2, 1, 0.5, 0.25 s): max \|Δz\| | 3.57e-12 nm | < 1e-6 nm | YES |
| Zero excitation: max \|displacement\| | 0.0 | < 1e-12 | YES |
| Long-time equilibrium residual (t = 7425.8 s) | 2.22e-6 °C | < 1e-5 °C | YES |
| Injection (+3.50, −2.00) px, +18.00 nm → recovered | (+3.709, −2.039) px, +18.000 nm | ±0.35 px, ±0.05 nm | YES |
| Injection errors | 0.209, 0.039 px; 0 nm | as above | YES |
| Automated tests | **27 passed** (latest 19.5 s; observed ≈11–20 s) | — | YES |
| Figure exports | **9 figures × 4 formats = 36 files** at 600 dpi PNG/TIFF + PDF/SVG | programmatic DPI/text checks | YES |

---

## Discussion

- **Why drift continues on a plateau:** a flat programmed stage temperature is not thermal equilibrium. Heat continues to flow from the stage into the slower holder, scanner environment and enclosure; `dθ/dt` and `dd/dt` remain non-zero until all nodes reach `L⁻¹f`. The fast stage node can be near its setpoint while holder/scanner imbalances still produce substantial drift. Because the modes have different signs/weights in `B`, lateral drift can reverse during the hold while vertical drift keeps rising, so constant-velocity correction would fail.
- **Image consequences:** over the 132 s nominal scan, lateral drift changes feature positions non-uniformly and vertical drift adds a +71 nm mean bias that more than doubles apparent feature heights. The phase-correlation shift is smaller than the pixel-time mean applied drift because the drift evolves during the scan (shear/bending), not a pure translation; uniform-injection tests isolate estimator accuracy.
- **Held-out and sweeps:** stronger/faster forcing increases drift magnitudes and hold drift rates under unchanged assumptions. The hold-duration sweep shows that timing of a scan relative to the programme phase matters as much as total hold length, and that identical early-hold states give identical images.

---

## Limitations

- Synthetic reduced-order model: four linear RC nodes, constant parameters, instantaneous linear thermomechanical map; no spatial gradients/FEM, tip–sample physics, PI controller, scanner dynamics, retrace or mechanical inertia.
- Parameters are illustrative assumptions; **no experimental calibration or measured AFM data**; no claim of real-instrument accuracy. Validation is numerical/procedural/synthetic only.
- Noise is additive stationary AR(1) readout noise with assumed convex sensor weights; no sensor bias/quantization/cross-correlation or noise feedback.
- Reference surface is deterministic synthetic topography.
- No repeat-cycle or correction/sensor-placement extensions under the scope freeze.
- Time-varying scans mean phase-correlation shift differs from mean applied drift; this is reported, not hidden.

---

## Conclusion

A compact, interpretable four-node thermal RC digital twin reproduces the central challenge behaviour: after the stage programme reaches a flat plateau, internal thermal states and tip–sample displacement continue to evolve — nominal hold drift +56.81 nm in z with remaining vertical rate +0.455 nm/s 20 s after hold onset, while the stage is already at 92.2% of its step. The twin converts this drift into visible raster distortion (nominal image RMSE 74.68 nm, mean bias +70.89 nm), generalises consistently to a separate held-out programme (RMSE 138.67 nm), and quantifies how heating rate and hold duration change both drift and image. All numerical, limit-case, injection and export checks pass (27 tests, 36 figure files), while remaining explicitly a synthetic, uncalibrated model.

---

## Reproducibility, deliverables and references

- **Full reproduction:** `python run.py --all` from `G:\michack-afm\challenge-2.10` using the existing `.venv`; tests: `python -m pytest` → 27 passed.
- **Key deliverables:** `README.md`, `docs/` (methodology, assumptions/limitations, requirements mapping, validation report, reproducibility), `results/` (actual CSV/JSON tables, provenance, plot-ready figure data), `figures/` (9 figures × PNG/TIFF 600 dpi + PDF/SVG, captions, manifest, design standard, validation report), `notebooks/walkthrough.ipynb`, `submission/` (summary, 2-min demo script, checklist).
- **References:** official Challenge 2.10 brief (`2.10_README.md`, `ThermalDrift.pdf`); Dickbreder et al., DOI 10.3762/bjnano.14.101; Ophus et al., DOI 10.1016/j.ultramic.2015.12.002; Degenhardt et al., DOI 10.1088/1361-6501/ac9992; Bacher & Madsen, DOI 10.1016/j.enbuild.2011.02.005; Gebhardt et al., DOI 10.1016/j.cirp.2014.03.029; Salmons et al., DOI 10.1016/j.ultramic.2010.01.006; Mosse et al., DOI 10.1016/j.ultramic.2026.114416.

