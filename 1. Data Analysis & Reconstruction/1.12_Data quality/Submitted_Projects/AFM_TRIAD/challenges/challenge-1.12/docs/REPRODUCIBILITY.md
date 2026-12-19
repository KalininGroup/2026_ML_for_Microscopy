# Reproducibility Guide

## 1. Environment

- Existing venv: `G:\michack-afm\.venv\Scripts\python.exe` — Python **3.11.9** (win32), no new packages installed, no network used.
- Versions actually verified in this environment: numpy 2.4.6, scipy 1.17.1, pandas 3.1.2, matplotlib 3.11.2, scikit-image 0.26.0,
  scikit-learn 1.9.1 (unused), pytest 9.2.0, Pillow 13.0.0, nbformat 5.11.1, nbclient 0.11.0.
- Shared reader: `afm_nhf_io` from `G:\michack-afm\shared-tools\afm_nhf_io` (wraps NSFopen 2.5.1 + h5py) — read-only import.
- Hardware context: 8 logical CPUs, 6 GB RAM (shared, ~0.25 GB free during runs); single process, peak Python working set ~64 MB
  (one file loaded at a time; 500×500 float64 arrays are small).

## 2. Commands

```powershell
cd G:\michack-afm\challenge-1.12

# full regeneration of results/ + figures/ from the read-only 40 NHF files (about 20–25 min)
G:\michack-afm\.venv\Scripts\python.exe run.py --all

# single scan
G:\michack-afm\.venv\Scripts\python.exe run.py --image G:\michack-afm\datasets\1.12\Bob_A_19.nhf
G:\michack-afm\.venv\Scripts\python.exe run.py --image G:\michack-afm\datasets\1.12\Bob_A_19.nhf --json

# calibration only (recomputes configs/calibration.json from the 40 real scans)
G:\michack-afm\.venv\Scripts\python.exe run.py --calibrate

# figures + captions + manifest + validation report from existing results (~2.5–3.5 min)
G:\michack-afm\.venv\Scripts\python.exe run.py --figures-only

# verify exports and numerical consistency only (fast)
G:\michack-afm\.venv\Scripts\python.exe run.py --validate-figures

# tests
G:\michack-afm\.venv\Scripts\python.exe -m pytest tests -q
```

Useful options: `--out-dir <results_dir>` (results directory; default `./results`), `--figures-dir <dir>`, `--data-dir <nhf_dir>`,
`--scoring-config`, `--calibration`, `--corruption-config`, `--skip-figures`, `--quick N` (development only; subsets break full-cohort
figure checks). The dataset directory is resolved from `--data-dir`, env `AFM_112_DATA_DIR`, `G:\michack-afm\datasets\1.12`, or
`..\datasets\1.12`. If the dataset is absent, tests that need real NHF files are skipped with a clear `pytest.skip` message
(unit/synthetic tests still run).

## 3. Determinism and seeds

- Scoring has no random component. Calibration constants are deterministic medians of the 40 clean scans
  (`results/real_scores.csv` medians equal `configs/calibration.json` to < 1e-12; verified by tests and validation report).
- Corruption RNG: `numpy.random.default_rng(seed)` with

  `seed = 20261117 + 100003*file_index + 1009*kind_code + 7*level_index`

  where `file_index` is the alphabetical index among the 40 NHF files, kind codes: noise=0, row_offsets=1, row_gain=2,
  spikes_density=3, spikes_amplitude=4, blur=5, shared_stripe=6 (blur ignores the RNG). Every seed is stored per row in
  `results/corruption_runs.csv`.
- Figure rendering is deterministic given results; SHA-256 checksums of all 32 export files are in `figures/FIGURE-MANIFEST.csv` and
  `figures/provenance.json` (regeneration refreshes checksums and PDF/SVG metadata timestamps).
- SVGs use `svg.hashsalt` fixed per figure id.

## 4. Result files (`results/`)

| File | Rows / content |
|---|---|
| `real_scores.csv` | 40 clean scans: score, 4 sub-scores, 25 features, raw+oriented baselines, warnings, NHF metadata (`created`, `item_name`, `probe_model`, `probe_k`, `setpoint`, `wavemode_amplitude`, `resonance_frequency`, `scan_line_rate`, `scan_direction`, `rect_axis_range`, `raw_unit`) |
| `orientation_audit.csv` | 40 scans: detrended correlations and mid-band NCC under same/flip_rows/flip_cols/flip_both/transpose; best transform by each criterion |
| `corruption_runs.csv` | 1,480 rows (40 scans × 37 levels): per-run score, sub-scores, features, raw+oriented baselines, distortion metrics, seed, corruption parameters, warnings |
| `corruption_summary.csv` | 37 rows (corruption × level): pooled n, median/mean/std/p05/p25/p75/p95/min/max Q, paired delta, relative delta, clean>corrupted fraction, sub-score medians and deltas |
| `corruption_summary_by_session.csv` | same split by session (Albert/Bob/Clara/Diana) |
| `corruption_metric_summary.csv` | 37 levels × 5 metrics: oriented median, delta, relative delta, fraction clean > corrupted |
| `metric_severity_correlation.csv` | 7 corruptions × 5 metrics: median/mean/p05/p95 Spearman ρ, fractions ρ<0, ρ≤−0.8, ρ≤−0.95 |
| `metric_severity_correlation_per_image.csv` | 40 scans × 7 corruptions × 5 metrics: per-scan ρ |
| `detail_preservation.csv` | 400 rows (40 scans × 10 blur σ including clean): score, sub-scores, features, distortion/retention metrics, oriented metrics |
| `feature_summary.csv` | 34 features/sub-scores/baselines: n, mean, std, min, p05, p25, median, p75, p95, max |
| `session_summary.csv` | per-session median/min/max of Q, sub-scores, key features, baselines |
| `cases.json` | extremes (best/worst Q, highest/lowest detail, noise, NCC, row artifact), named scans, adversarial shared-stripe levels, baseline-failure list (metric-level cells with clean>corrupted < 0.5) |
| `summary.json` | headline numbers, calibration, weights, orientation summary, per-family level tables, blur trajectories, baseline severity matrix, run info |

## 5. Runtime observations (this machine)

| Stage | Wall time |
|---|---|
| Load + clean assess one NHF (≈1–2 s load via NSFopen + ≈0.4–0.8 s engine) | ~2–3 s |
| Full evaluation: 40 clean + 1,480 corrupted assessments (single pass per file, ~25–35 s/file) | **~17–18 min** |
| Calibration pass over 40 files | ~2–3 min |
| Figures: 8 figures × 4 formats at 600 DPI + captions/manifest/validation | ~2.5–3.5 min |
| `run.py --all` end-to-end | **~20–25 min** |
| `pytest tests -q` | ~35–45 s (incl. 1-file quick pipeline smoke test) |

## 6. Verification artefacts

- `figures/FIGURE-VALIDATION-REPORT.md` — export format/DPI/vector checks (8/8), numerical consistency checks (33/33),
  font verification, physical-unit verification, visual inspection record, provenance checks; overall status **PASS**.
- `figures/export_verification.json` — raw Pillow/XML/PDF inspection results per figure.
- `figures/font_verification.json` — resolved Times New Roman faces (`times.ttf`, `timesbd.ttf`, `timesi.ttf`), no fallback.
- `configs/visual_inspection.json` — inspection log of the final PNGs (issues found and resolved).
- `notebooks/walkthrough.ipynb` — executed notebook demonstrating single-scan scoring and result tables.

## 7. Data access and non-redistribution

The 40 Nanosurf NHF files were already present at `G:\michack-afm\datasets\1.12\` (official Challenge 1.12 dataset; see
`execution-tracking/official/1.12_README.md` for the Google Drive link). This project only reads them. No raw NHF data are copied
into `challenge-1.12/`, into figures, or into any archive; derived tables in `figures/data/` contain no raw image pixels.
