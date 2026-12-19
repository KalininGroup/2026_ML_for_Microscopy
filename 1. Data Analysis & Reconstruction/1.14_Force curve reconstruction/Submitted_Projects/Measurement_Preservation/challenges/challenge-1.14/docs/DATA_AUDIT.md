# Data audit — Challenge 1.14 (official Polymer WMNMA dataset)

## Source and access
- Official challenge README (saved at `../execution-tracking/official/1.14_README.md`) links the dataset Drive folder `1unetbnQ4xjkuG20zNpOVhn8xD7q-akBs`.
- The public folder page displays title "Polymer WMNMA"; its embedded folder view resolves to shared subfolder `1vrB2NtCLpV2JT670C5SPF-2VvfdADjgu` containing 9 files.
- Independent inventory (HTTP byte size from Drive + downloaded file size check): **9 files, 4,947,850,798 bytes = 4.9479 GB** (decimal), matching the previously reported ~9 files / ~4.95 GB. Individual sizes: 54,900,974; 90,043,114; seven × 686,129,530 bytes (54.9–686.1 MB range matches reported 55–686 MB). Raw inventory: `../execution-tracking/drive-audit/inventory-raw.json`.
- All 9 files were downloaded and evaluated; no substitution with synthetic data.

## Container and readers
- Actual files have the HDF5 signature `\x89HDF\r\n\x1a\n` and Nanosurf NHF version **2.6** metadata; format was verified from the real files rather than assumed. No binary offsets were guessed.
- Two independent readers opened the real files:
  - `NSFopen.read` 2.5.1 — used by the pipeline; lazy per-pixel curve access (`block`, `curve`, `interaction`, `deflection`, `z_wave`).
  - `nanosurf.utils.io.nhf_reader` 2.0.7 (official Nanosurf package) — independent structural cross-check: both recognize the same 2.6 file, 2 segments (`Forward`, `Backward`), 12 channels per segment including `Fast In Deflection (16bit)` with 10,878,976 int16 values for the 166-sample file = 65,536 × 166.
- On the Challenge 1.12 image file, calibrated `Topography` agreed exactly between both readers (max abs difference 0.0 m, shared reader gate). For 1.14, NSFopen force conversion was checked numerically against the stored calibration: `force = interaction × sensitivity × spring_constant`.

## File inventory (evaluated IDs are sorted filename order)
| ID | File (abbreviated) | Bytes | Map | Samples/curve | f_wave (kHz) | Probe | k (N/m) | Sensitivity (m/V) | Scan size (µm) |
|---|---|---:|---|---:|---:|---|---:|---:|---:|
| F01 | 2026-10-13 … SBS-PS_SP0.06 | 54,900,974 | 256×256 | 166 | 18 | WM0.8PTD | 0.94052 | 6.416e-8 | 1×1 |
| F02 | 2026-10-20 … SBS-PS_10kHz | 90,043,114 | 256×256 | 300 | 10 | WM0.8PTD | 0.98897 | 7.582e-8 | 7×7 |
| F03 | fast_WNMA … 104.875deg … 2026-02-22 | 686,129,530 | 512×512 | 612 | 4.9 | SelfAdjust-Air | 0.28575 | 1.363e-7 | 20×20 |
| F04 | fast_WNMA … 106.0deg … 2026-02-22 | 686,129,530 | 512×512 | 612 | 4.9 | SelfAdjust-Air | 0.30470 | 1.331e-7 | 20×20 |
| F05 | fast_WNMA … 106.0deg … 2026-02-23 09:00 | 686,129,530 | 512×512 | 612 | 4.9 | SelfAdjust-Air | 0.30927 | 1.324e-7 | 5×5 |
| F06 | fast_WNMA … 106.0deg … 2026-02-23 12:57 | 686,129,530 | 512×512 | 612 | 4.9 | SelfAdjust-Air | 0.33521 | 1.242e-7 | 5×5 |
| F07 | fast_WNMA … 95.4118deg … 2026-02-22 | 686,129,530 | 512×512 | 612 | 4.9 | SelfAdjust-Air | 0.33985 | 1.278e-7 | 20×20 |
| F08 | fast_WNMA … 95.4118deg … 2026-02-23 | 686,129,530 | 512×512 | 612 | 4.9 | SelfAdjust-Air | 0.31124 | 1.293e-7 | 5×5 |
| F09 | fast_WNMA … 96.4706deg … 2026-02-22 | 686,129,530 | 512×512 | 612 | 4.9 | SelfAdjust-Air | 0.30447 | 1.330e-7 | 5×5 |

(Full names and metadata: `../execution-tracking/data-audit/audit-1.14.json`, `results/eval_metadata.json`.) Angle/degree tokens in filenames are retained as identifiers only; the dataset metadata does not define them further, so they are not used as physical labels.

## WaveMode acquisition structure and channels
- Each subgroup represents one scan direction (`Forward`, `Backward`) and contains scalar per-pixel channels: `Deflection`, `Position X/Y/Z`, `X/Y-Controller Out`, `Z-Controller In`, `Z-Controller PID Out`, `WaveMode Baseline`, `NMA Deflection Baseline`, `Topography` (float64, m), plus the fast periodic channel `Fast In Deflection (16bit)` (int16) with length `n_curves × samples`.
- `samples` = samples per wave period (166, 300 or 612), equal to `f_wave` × period; `turn_index` = sample of closest approach (84, 151, 306 respectively), verified as the minimum of the Z wave. Each curve contains approach (samples 0..turn) and retract (turn..end).
- Measurement is in air (`measurement_environment = air`) at 18 kHz / 10 kHz / 4.9 kHz wave frequency; scan line rate 4.0 / 4.0 / 1.1 Hz. All reported from file metadata.

## Calibrated force signal
NSFopen defines for each pixel:
- `interaction(t)` = amplitude-corrected deflection minus free wave, baseline removed [V].
- `z(t)` = free-wave Z modulation × deflection sensitivity [m] (shared across pixels; period ≈ 55.2 µs / 99.7 µs / 204.3 µs).
- `force(t)` = `interaction(t) × sensitivity [m/V] × spring_constant [N/m]` [N]; reported here in nN (`×1e9`).
- Observed force ranges are nN-scale (e.g., F01 block: about −1.8 to +4.2 nN; F02: −5 to +16 nN; F03: −15 to +11 nN). This is the calibrated WaveMode NMA interaction force from the stored calibration graph, not an independent quasi-static AFM force-curve calibration. No calibration constants were invented; all come from file metadata.
- Curves are periodic and contain a repulsive peak near closest approach and a retract adhesion dip (e.g., F01 median peak ~3.15 nN, adhesion ~1.18 nN; F02 median peak ~7.7 nN, adhesion ~2.8 nN). Some pixels show anomalous oscillatory curves (see failure cases), which motivates per-curve worst-case reporting alongside pooled means.

## Units/edge cases checked
- No NaN/infinite values in tested batches; block shapes match `(n_curves, samples)`.
- Layer orientation: pixel index = row × nx + col; held-out bands are contiguous row ranges, so related curves from the same map region stay in one group.
- Reader memory: metadata open ~0.5–1 s; force blocks are read lazily (`block(first, stop, scan)`), so 686 MB files are never loaded whole.
