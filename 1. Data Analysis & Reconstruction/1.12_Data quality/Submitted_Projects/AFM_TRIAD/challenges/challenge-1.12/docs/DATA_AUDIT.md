# Data Audit — 40 real Nanosurf NHF 2.6 scans (Challenge 1.12)

Sources: read-only dataset directory `G:\michack-afm\datasets\1.12\` and pre-computed metadata audit
`execution-tracking/data-audit/audit-1.12.csv` / `.json`, cross-checked against the files by this project.

## 1. Files and integrity

| Item | Verified value |
|---|---|
| Files | **40** `*.nhf` (Nanosurf NHF 2.6, HDF5 container) |
| Size | each **22,562,562 bytes**; total **902,502,480 bytes (0.903 GB)**; audit CSV sizes match disk sizes for all 40 files |
| Measurement | line-based `wavemode`, shape **500 × 500**, scan direction `up`, scan line rate 2.0 Hz, overscan 10 % |
| Scan range | `rect_axis_range = [1e-6, 1e-6]` m → **1 µm × 1 µm**, 45° rotation, **2 nm / px** lateral sampling |
| Channels per direction | 10 (Deflection, Position X/Y/Z, X/Y-Controller Out, Z-Controller In/PID Out, WaveMode Baseline, Topography); the engine uses **Topography Forward + Backward only** |
| Units | Topography raw unit **metres** (`m`); converted ×1e9 to **nm** inside the loader; Deflection in V (not used) |
| Missing data | 0 NaN pixels in Topography (audit), 0 non-finite pixels encountered by the engine |
| Raw Topography (with tilt) | forward std **0.60–17.43 nm**, peak-to-peak **3.95–64.48 nm** — dominated by scanner tilt/offset (~1.3 µm mean height) |

Raw files are never modified, moved or copied into this project.

## 2. Acquisition groups (metadata only — not quality labels)

All 40 files share **one probe model WM0.3PTD and one `probe_uuid`** (`366c1f31-…`), so this dataset cannot test tip-to-tip
degradation and provides no probe-change ground truth. Four distinct calibration/acquisition groups exist, matching filename
prefixes (8/16/8/8 files):

| Prefix (session) | n | Dates (UTC) | Setpoint | WaveMode amplitude (median) | Excitation amplitude | Spring constant k (N/m) | Sensitivity (m/V) | Resonance (Hz) | Q factor |
|---|---|---|---|---|---|---|---|---|---|
| Albert | 8 | 2025-11-07 | 0.004028 | 0.0306 | 0.020645 | 0.35598 | 3.735e-7 | 344,843.5 | 63.47 |
| Bob | 16 | 2025-11-10, 2025-11-11 | 0.005420 | 0.0433 | 0.020645 | 0.35598 | 3.735e-7 | 354,134.2 | 56.61 |
| Diana | 8 | 2025-11-12 | 0.007617 | 0.0930 | 0.020645 | 0.35598 | 3.735e-7 | 359,950.3 | 57.01 |
| Clara | 8 | 2025-11-14 | 0.007617 | 0.0758 | 0.028153 | 0.35598 | 3.735e-7 | 355,196.9 | 57.37 |

**Naming caution.** Filename prefix indicates the acquisition session and is used only for grouping/reporting. Suffix letters
A/B/C in filenames are **not** metadata `item_name` and do not map cleanly to calibration groups or quality; they are never used as
labels. The `item_name` metadata itself is A/B/C within every session (Albert 3/3/2, Bob 6/6/4, Clara 3/3/2, Diana 3/3/2) and is
not treated as a quality grade either. **No real quality labels exist in this dataset.**

## 3. Preprocessing-relevant observations

1. **Tilt dominates raw roughness.** Raw std 0.6–17.4 nm vs **plane-detrended roughness Rq 0.21–1.01 nm** (median 0.387 nm).
   After OLS plane removal per direction, residual slow vertical shading remains visible in some scans (e.g. Albert series) and is
   not reproducible between directions; it is excluded from the band-limited detail features and penalised via consistency when
   direction-specific.
2. **Raw forward–backward correlation is inflated by shared tilt.** The metadata audit reports raw Topography correlations
   0.953–0.9999 (mean 0.996). After plane removal the full-band detrended correlation is **0.669–0.987** (median 0.887) and the
   mid-band (DoG 1–4 px) NCC is **0.510–0.821** (median 0.743). The lowest raw correlation, Bob_B_2 (0.953), is a very flat scan
   (raw ptp 4.1 nm) where tilt dominates; after detrending its full-band correlation is 0.924 and its mid-band NCC is 0.532.
   Scoring therefore uses detrended, band-limited quantities, never raw correlations.
3. **Empirical orientation audit** (`results/orientation_audit.csv`, Figure 4d). Planes removed, then Forward compared with
   Backward under geometric transforms. `same` is the best orientation for **40/40** scans by both full detrended correlation and
   mid-band NCC. Median mid-band NCC: same **0.743**, flip rows **0.0008**, flip cols **0.186**, flip both **0.0002** (transpose
   ≈ 0). The row order and column order of Forward and Backward are therefore identical (row i ↔ row i, column j ↔ column j);
   no flip is applied. Column flips are less destructive than row flips because horizontal banding dominates real scans.

## 4. Feature distributions across the 40 real scans (`results/feature_summary.csv`)

| Feature (units) | min | median | max | Notes |
|---|---|---|---|---|
| Noise σ_n (nm) | 0.0797 | 0.0895 | 0.0994 | tight per-session values: Albert ≈ 0.098, Bob ≈ 0.090, Clara ≈ 0.080, Diana ≈ 0.083–0.088 |
| Coherent mid-band detail coh_mid (nm) | 0.0784 | 0.1103 | 0.1793 | reproducible fine texture; drives the Detail pillar |
| Coherent coarse-band detail coh_coarse (nm) | 0.0625 | 0.0956 | 0.2043 | reproducible larger corrugation |
| Row-offset excess σ_row,ex (nm) | 0.0092 | 0.0138 | 0.0336 | direction-specific line jitter is present in every real scan |
| Column-offset excess σ_col,ex (nm) | 0.0065 | 0.0082 | 0.0098 | direction-specific slow drift component |
| Mid-band NCC | 0.5102 | 0.7426 | 0.8210 | lower in noisy Albert scans and in Bob scans with low reproducible texture |
| Full-band detrended NCC | 0.6692 | 0.8870 | 0.9867 | inflated by banding; diagnostic only |
| Spike fraction (>6σ_n in H_hp) | 0 | 0 | 9×10⁻⁶ | only 4/40 scans contain 1–2 outlier pixels (Bob_C_23 1, Diana_A_1 2, Diana_C_6 2, Diana_C_7 1); negligible L impact |
| Rq_T (nm) | 0.2108 | 0.3868 | 1.0139 | baseline roughness of the trace–retrace average |
| Laplacian variance (nm²) | 0.0256 | 0.0399 | 0.0676 | baseline sharpness |
| Brenner gradient (nm²) | 0.0071 | 0.0092 | 0.0345 | baseline sharpness |
| SNR = Rq_T/σ_n | 2.31 | 4.28 | 12.72 | baseline SNR |

**Score summary** (`results/real_scores.csv`): Q mean **73.19** ± 5.01, median **75.53**, IQR 68.10–77.32, range **64.09–79.25**
(best Bob_C_26, worst Bob_C_4). Session medians: Albert **69.9**, Bob **71.5**, Clara **75.5**, Diana **77.9**. Bob is bimodal
(some scans at 76–79, several at 64–65); the split does not align with filename suffix letters or metadata `item_name`.

**Real-data caveats reported factually.**
- Cross-direction offsets are real: every scan has positive σ_row,ex (0.009–0.034 nm), so the Line/Artifact sub-score is not 100
  for any clean scan (46.7–83.8); this reflects direction-specific line jitter present in the experimental data.
- The highest-detail Bob scans (Bob_A_19, Bob_C_22, Bob_C_26, Bob_B_25) also have the highest σ_row,ex (0.021–0.034 nm), producing a
  negative Detail–Line sub-score correlation (**r = −0.73** across 40 scans, Figure 4c); the geometric combination prevents either
  pillar from being ignored. Q–Detail r = 0.80, Q–Consistency r = 0.99, Q–Noise r = 0.48, Q–Line r = −0.23.
- The score ranks real scans relative to the cohort; without external labels these rankings are descriptive, not verified
  ground truth.
