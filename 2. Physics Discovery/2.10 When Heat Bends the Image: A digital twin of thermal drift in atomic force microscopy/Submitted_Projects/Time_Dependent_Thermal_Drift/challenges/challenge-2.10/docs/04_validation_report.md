# Validation Report — Challenge 2.10 Digital Twin (team MTC)

**Project:** Modeling Time-Dependent Thermal Drift and Raster-Scan Distortion in Atomic Force Microscopy  
**Scope of validation:** numerical, limiting-case, unit/sign, config-separation and synthetic image-recovery checks.  
**Not validated:** experimental accuracy of a real AFM (no experimental data exist in this project). All parameters are illustrative assumptions; no calibration claim is made.

---

## 1. Automated test suite

| Item | Value |
| --- | --- |
| Command | `G:\michack-afm\.venv\Scripts\python.exe -m pytest` (run from `G:\michack-afm\challenge-2.10`) |
| Environment | Python 3.11.9; numpy 2.4.6; scipy 1.17.1; matplotlib 3.11.2; pandas 3.1.2; pytest 9.2.0; Pillow 13.0.0; pypdf 7.4.0 |
| Latest full result | **27 passed** (latest run 19.49 s; observed 11–20 s across runs; zero failures, zero errors, zero skips) |
| Test files | `tests/test_thermal.py` (8), `tests/test_raster.py` (7), `tests/test_configs.py` (6), `tests/test_pipeline.py` (4), `tests/test_validation.py` (2) = 27 |

### 1.1 Test coverage map

| Test | What it proves |
| --- | --- |
| `test_zero_excitation_gives_zero_displacement_and_zero_rates` | Programme at ambient 25 °C gives exactly zero state, drift and rates; sensor noise still exists as readout noise |
| `test_long_time_constant_heating_reaches_analytical_equilibrium` | After 15 τ_slow = 7425.8 s at constant 37 °C, θ matches `L⁻¹ f` within 1e-5 °C; derivative is zero; B mapping matches |
| `test_continued_drift_during_constant_temperature_plateau` | At hold+20 s stage is 92.2% of step and <1 K from setpoint, yet `dz/dt = 0.455 nm/s`, lateral rates >0.0003 µm/s; hold changes +56.81 nm (z), +0.0674 µm (x), +0.0543 µm (y); lateral rate changes sign within hold |
| `test_units_sign_conventions_and_linear_mapping` | µm/K → x/y µm, z nm ×1000; linearity; coefficient signs; rate mapping; 12 table rows; custom matrix conversion |
| `test_matrix_exponential_matches_independent_ode_solver` | Exact piecewise-linear propagation vs DOP853 within 1e-6 °C / 1e-3 nm |
| `test_output_time_step_invariance` | Output steps 2, 1, 0.5, 0.25 s agree at common times within 1e-6 nm in z |
| `test_network_stability_and_time_constants` | Symmetric positive-definite L, all eigenvalues negative, four ordered τ ≈ [7.725, 13.114, 108.225, 495.054] s; independent RK45 comparison on unsorted non-uniform requests |
| `test_virtual_sensor_noise_statistics_determinism_and_no_feedback` | 4 channels; convex weights; model expectation equals weighted nodes; observed−model = noise; realized std and lag-1 correlation consistent with σ, ρ; seeded determinism; zero-noise variant leaves drift arrays bit-identical |
| `test_timed_raster_trajectory_definition` | Line time 0.516 s, total 132.096 s (full config), pixel-centre timestamps, constant in-line dwell, return jump = dwell + flyback; unsupported mode raises |
| `test_zero_drift_reconstruction_equals_reference` | Zero drift → distorted equals reference (<1e-9 nm), RMSE ~0, shifts ~0 |
| `test_reference_surface_is_deterministic_and_bounded` | Same seed reproduces surface exactly; finite nm-scale topography; out-of-domain query raises |
| `test_distortion_formula_sign_and_native_units` | `z_dist = z_ref(x−dx, y−dy) + dz` verified against direct sampler; wrong-sign sampling differs; metrics unit-consistent; pitch = 4/127 µm |
| `test_known_shift_and_offset_injection_recovery_with_sign` | +3.5/−2.0 px, +18 nm injection recovered with correct signs and tolerance; opposite-sign injection (−4.0, +2.5 px, −25 nm) recovered; pure +30 nm offset gives mean bias +30 nm; zero shift ~0 |
| `test_phase_correlation_self_shift_is_zero` | Zero displacement gives zero shift and zero RMSE |
| `test_drift_outside_reference_margin_raises` | Queries outside extended surface domain raise `ValueError` instead of extrapolating |
| `test_programme_files_contain_only_excitation_not_model_parameters` | All 9 programme JSONs contain only allowed programme keys and none of the forbidden model/noise/thermomechanical keys; model config has no waypoints; calibration = none |
| `test_all_programmes_parse_with_valid_hold_phases` | All 9 programmes parse; start at ambient; heat/hold/cool phases; hold constant and positive; hold end at ambient |
| `test_heldout_programme_is_distinct_and_kept_out_of_setup` | Held-out differs in heating rate (5 vs 3 °C/min), hold temperature (40 vs 37 °C), hold duration (360 vs 300 s), cooling rate (2.5 vs 3 °C/min); `selected_using_model_parameters=false`; absent from sweeps; a-priori policy recorded |
| `test_sweep_conditions_match_declared_parameter_values` | Sweep files match declared rates [1.5, 3.0, 6.0] °C/min and holds [60, 180, 300, 600] s; single-factor designs; scans fit inside each programme |
| `test_configuration_validation_errors` | Negative capacitance, missing conductance, bad sensor weights, 5 sensor channels, missing axis, misaligned/duplicate/non-constant hold all raise `ValueError` |
| `test_cli_parser_accepts_model_and_programme_independently` | `--model-config` and `--programme` accepted independently/in either order; `--all`; scan/start/plot flags; unknown flag exits |
| `test_simulate_shapes_units_and_summary_consistency` | Shapes, finite values, summary equals raw-array extrema/hold changes, scan difference = distorted−reference, 4-sensor long table, time grid |
| `test_sweeps_run_end_to_end_with_expected_effects` | 3 heating-rate + 4 hold-duration rows; all columns finite; hold-rate and hold-change increase with heating rate; early-plateau image RMSE decreases; 60 s cooling image differs; common-window identity explained |
| `test_cli_single_run_uses_separate_heldout_programme_and_writes_files` | Subprocess CLI with held-out file writes timeseries/sensors/summary/scan metadata; strict JSON; matches independent in-process run to 1e-10 relative; held-out stress > nominal |
| `test_cli_without_arguments_exits_with_error` | Returns exit code 2 with usage |
| `test_full_validation_suite_passes_on_synthetic_scope` | Combined solver, step-invariance, limits and injection checks pass; error-series arrays correct |
| `test_injection_validator_fails_when_tolerance_is_unreasonably_tight` | Validator reports failure for deliberately unrealistic 0.001 px tolerance |

---

## 2. Numerical consistency results (`results/validation_summary.json`)

| Check | Actual result | Tolerance | Pass |
| --- | ---: | ---: | :---: |
| Matrix-exponential piecewise-linear vs independent `solve_ivp` DOP853 (restarted at each programme waypoint; 2041 evaluation times; `rtol=1e-10`, `atol=1e-12`) — max \|ΔT\| | **1.8378e-9 °C** | < 1e-6 °C | YES |
| Same — RMS \|ΔT\| | 1.9494e-10 °C | — | — |
| Same — max \|Δx\| | 1.8755e-10 µm | < 1e-6 µm | YES |
| Same — max \|Δy\| | 1.3509e-10 µm | < 1e-6 µm | YES |
| Same — max \|Δz\| | 1.6348e-8 nm | < 1e-3 nm | YES |
| Output-step invariance (2, 1, 0.5, 0.25 s; 511 aligned common probe times) — max \|Δx\| | 1.7805e-14 µm | < 1e-9 µm | YES |
| Same — max \|Δy\| | 1.3156e-14 µm | < 1e-9 µm | YES |
| Same — max \|Δz\| | **3.5669e-12 nm** | < 1e-6 nm | YES |
| Zero-excitation limit: max \|displacement\| (native mix dx/ dy/ dz) | **0.0** | < 1e-12 | YES |
| Long-time equilibrium: constant 37 °C at t = 7425.81 s (15 τ_slow), max \|θ − θ_ss\| | **2.2235e-6 °C** | < 1e-5 °C | YES |

Notes:

- The independent DOP853 reference uses exactly the same declared state equation and piecewise-linear input but a different numerical integrator; agreement verifies the implementation of the exact propagator, not the physical truth of the model.
- The first draft of the time-step invariance check used 81 unaligned probe times and linearly interpolated output arrays, which penalised coarse output sampling rather than the solver (initial apparent difference 0.00344 nm). The check was corrected to compare **common times that are exact grid points for all tested output steps** (multiples of 2 s plus hold boundaries and corners), verifying the output-grid invariance of the exact propagation as intended. The final value is 3.57e-12 nm.
- All residuals are orders of magnitude below stated tolerances; every check in `validation_summary.json` reports `pass: true`, and `all_pass: true`.

---

## 3. Limiting-case and physical-consistency results

| Check | Actual result | Interpretation |
| --- | --- | --- |
| Zero excitation | Drift arrays all exactly 0; rates 0; node excess 0 | No spurious drift without thermal forcing |
| Long-time constant T | Residual 2.22e-6 °C; zero derivative at θ_ss; holder equilibrium 36.751 °C for 37 °C programme | Consistent with analytical steady state and energy balance with ambient leak |
| Network stability | L symmetric PD; eigenvalues −0.12944, −0.07626, −0.00924, −0.00202 s⁻¹ | Passive, strictly stable RC network |
| Time constants | 7.7254, 13.1139, 108.2250, 495.0539 s | Multi-time-constant behaviour; slowest mode drives post-hold tail |
| Plateau continuation (nominal) | At hold+20 s (260 s): stage 36.06 °C (92.2% of 12 K step, 0.94 °C below 37 °C setpoint); dx/dt = +0.753 nm/s, dy/dt = +0.589 nm/s, dz/dt = +0.455 nm/s. Hold (240–540 s): dz 110.15 → 166.96 nm (+56.81 nm); dx +0.1413 → +0.2087 µm (+0.0674 µm); dy +0.1068 → +0.1610 µm (+0.0543 µm); holder 80.6% of remaining equilibrium rise | Continued, non-constant drift during flat programmed plateau; lateral rates reverse sign inside hold |
| Unit/sign mapping | 1 K on holder → dx = +0.095 µm, dy = +0.070 µm, dz = +20.0 nm; 1 K on scanner → dx = −0.125 µm, dy = −0.090 µm, dz = −12.0 nm | Explicit µm/K → native units; linear and directionally consistent |
| Raster zero drift | max \|distorted − reference\| < 1e-9 nm (at 128×128 test; same spline query) | No spurious distortion without drift |
| Raster trajectory | Full config: line time 0.516 s; total scan 132.096 s; first pixel 110.001 s; last pixel 242.091 s; jumps 0.006 s = dwell + flyback | Explicit time model verified |
| Virtual sensors | 4 channels S1–S4; realized noise std 0.0262, 0.0191, 0.0306, 0.0219 °C vs configured σ 0.025, 0.018, 0.030, 0.022 °C; AR(1) lag-1 correlation within 0.12 of ρ; zero-noise variant leaves drift bit-identical | Noise statistical model and no-feedback property verified |

---

## 4. Synthetic imaging validation

| Check | Actual result | Tolerance | Pass |
| --- | ---: | ---: | :---: |
| Known injection: lateral x | +3.50 px injected → **+3.7093 px** recovered (error **+0.2093 px**) | ±0.35 px | YES |
| Known injection: lateral y | −2.00 px injected → **−2.0390 px** recovered (error **−0.0390 px**) | ±0.35 px | YES |
| Known injection: vertical offset | +18.000 nm injected → **+18.000000 nm** recovered (baseline-difference method; error 0.0 nm) | ±0.05 nm | YES |
| Raw mean bias (reference vs shifted surface) | +17.518 nm | — | Not used as isolated offset estimator because shifting a non-periodic surface changes mean height by 0.482 nm |
| Opposite-sign injection | (−4.0, +2.5) px, −25 nm → recovered signs negative/positive; mean offset difference −25.000 nm (exact) | ±0.40 px in test | YES |
| Pure vertical +30 nm | mean bias = +30.000 nm; phase shift ~0 | — | YES |
| Nominal scan (full 256×256) | RMSE 74.68 nm; NRMSE_std 4.018; mean bias +70.89 nm; max abs error 140.14 nm; phase shift recovered (+4.90, +3.23) px vs mean applied (+5.57, +4.19) px | Time-varying drift means phase-correlation effective shift need not equal mean applied shift | Reported, not used as pass/fail |
| Held-out scan (full 256×256) | RMSE 138.67 nm; NRMSE_std 7.460; mean bias +135.53 nm; max abs error 218.29 nm; recovered (+10.38, +8.03) px vs mean applied (+11.22, +8.49) px | Same caveat | Reported |

The difference between recovered and mean applied shift in the time-varying scans is physically expected: drift changes during the 132 s scan and produces shear/bending, not a uniform translation. The uniform-injection checks define and verify the estimator's sign and accuracy.

---

## 5. Reproducibility and figure-export verification

- `python run.py --all` regenerates every result and figure from configs. Last full run: validation `all_pass: true`; figure export checks `True` (36 files).
- All nine figures exported in four formats. Actual verification results: see `figures/FIGURE-VALIDATION-REPORT.md` §2 and `results/figure_validation.json`. Summary:
  - Every PNG reports embedded DPI = 599.9988×599.9988 via Pillow (PNG `pHYs` integer 23622 px/m; quantized 600-dpi target, difference 0.0012 dpi, within ±0.5 dpi check).
  - Every TIFF reports XResolution = YResolution = 600.0 and ResolutionUnit = 2 (inch), LZW compression, via Pillow TIFF tags.
  - Every PDF has 1 page, extractable vector text, embedded map images only where expected (figures 5, 7, 9b), and Times New Roman font mention.
  - Every SVG parses as XML, contains vector `<text>` elements and Times New Roman font-family declarations; raster `<image>` elements only where expected.
- Fonts: Times New Roman regular and bold found (`C:\Windows\Fonts\times.ttf`, `timesbd.ttf`); fallback not used (`results/figure_font_status.json`).
- Export manifest: `figures/FIGURE-MANIFEST.csv` (36 rows: figure_id, file, format, dpi, description, source_data, script, dataset_provenance, checksum_sha256, size_bytes, width_px, height_px).

---

## 6. Visual inspection, negative findings and limitations

- Actual visual inspection was performed with the image-read tool on the rendered images derived from the final exported PNGs. Findings, fixes, and final status are recorded in `figures/VISUAL_INSPECTION_NOTES.json` and reproduced in `figures/FIGURE-VALIDATION-REPORT.md` §6.
- Layout problems found in the first rendering pass (Fig 1 text overflow; Fig 2/3/7/8 annotation collisions; Fig 5/6 overlaps; Fig 9 limitations overflow) were corrected and the figures re-rendered and re-inspected. Final status: no unresolved overlaps, clipped labels, missing units/scale bars, or missing panels observed.
- Negative/nuanced findings kept explicit:
  1. Time-varying scans do not produce a pure uniform image translation; phase-correlation shift differs from pixel-time mean applied drift, and image NRMSE is large (4.02 nominal, 7.46 held-out).
  2. In the heating-rate sweep, faster heating increases hold drift rate/hold change but reduces early-plateau image RMSE in this fixed-timing design because of larger thermal lag at scan start; this is not a contradiction and is reported in README/docs/captions.
  3. In the hold-duration sweep with common scan start 330 s, 300 s and 600 s holds yield identical scanned images because both are in the identical early-hold state during 330–462 s; later peak/hold drift still differs.
  4. Model validation is synthetic/numerical only; no experimental calibration, no full instrument twin, no deep learning, no repeat-cycle or correction extensions.
- Validation establishes numerical and procedural correctness on synthetic inputs; it does **not** establish predictive accuracy for a real AFM instrument.
