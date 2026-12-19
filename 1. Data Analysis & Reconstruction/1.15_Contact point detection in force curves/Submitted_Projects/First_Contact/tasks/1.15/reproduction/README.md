# 1.15 · Detect first contact on force curves

On six held-out real WaveMode polymer maps (`S20, P23a, P23c, P22b, P23b, P22d`), applying the physics-posterior contact detector (`physics_v3`) increased median absolute steep-area forward/backward height mismatch from **1.43 nm** (raw / constant phase) to **3.84 nm**, improving **0/6** maps (equal-map mean gain **-161.986%**). All named baselines also worsened real steep mismatch relative to raw height (`two_line` 3.22 nm, `learned_old` 3.25 nm, `variance_ratio` 3.58 nm, `threshold_3sigma` 15.14 nm). On the separate synthetic benchmark (1,500 curves across 3 families, seed `999115`), `physics_posterior` achieved **2.66 samples** MAE versus **6.42 samples** for `two_line`, but a logistic realism classifier separated real from simulated curves with **100.0%** balanced accuracy in round 3 (limit 70.0%), confirming that simulated error does not validate real-curve correction.

## Offline verification (stdlib only, no raw data or model weights)

Requires Python 3.10 or later and no third-party packages. Works from any working directory and rejects file tampering even with `python3 -O`:

```sh
python3 -B replay.py
python3 -OB replay.py
```

This verifies the SHA-256 digests of the four compact evidence tables (`evidence_real_maps.csv`, `evidence_simulation.csv`, `evidence_realism.csv`, `evidence_development.csv`) and all seven standalone solver files under `solver/` (excluding external model weights `model.npz`), then recomputes every real-map median, baseline comparison, control count, simulation MAE, realism-classifier balanced accuracy, and development-gate check directly from the saved rows.

## Deeper rerun with organizer inputs

No raw `.nhf` scans, private outputs, or neural network weight files (`model.npz`) are distributed in this package. The standalone detector and analysis code missing from repository `main` (`4c8fc35`) is included cleanly under `solver/` (`detector.py`, `detector_config.json`, `analysis.py`, `config.json`, `summarize.py`, `contact.py`, `requirements.txt`).

### Dependencies and inputs

- Python 3.10+ (tested with 3.12), `numpy`, `scipy`, `h5py` (see `solver/requirements.txt`).
- Organizer Nanosurf WaveMode `.nhf` files from [MIC 3](https://kaliningroup.github.io/mic_hackathon_3/) task 1.15 placed in a local directory referenced by `NHF_DIR` containing the nine original `.nhf` filenames (sorted alphabetically: indices 0, 2, 3 are development maps `S13, P22c, P22a`; remaining 6 are held-out `S20, P23a, P23c, P22b, P23b, P22d`).
- **Excluded external model weight file**: `model.npz` (SHA-256 `4d5eb97f5738acf17c80177b3cf94b0bc6ef5ece89ca9c732279c95171fb9163`) is used only by the optional `learned_old` comparator (`solver/contact.py`). Without `model.npz`, `solver/detector.py` and `solver/analysis.py` still run for `physics_v3` and all non-learned baselines (setting `learned_old` to `NaN`). To reproduce the `learned_old` comparator arm as well, copy an authorized `model.npz` into the isolated scratch copy of `solver/` and verify its SHA-256 before running.

### Running the solver in an isolated scratch copy

Run only in a fresh copy outside Git, because `analysis.py` writes `development.json` / `per_map_final.json` and `summarize.py` writes `FINAL_SUMMARY.json` into its working folder:

```sh
work=$(mktemp -d)
cp -R solver "$work/solver"
cd "$work/solver"
export NHF_DIR=/path/to/authorized/nhf_dir
python3 -B analysis.py dev
```

Only when intentionally auditing the held-out maps on authorized inputs in isolation:

```sh
python3 -B analysis.py final
python3 -B summarize.py
```

To score standalone approach-first 150-sample force curves directly without organizer `.nhf` files:

```sh
python3 -B -c "import json, numpy as np, solver.detector as d; cfg=json.load(open('solver/detector_config.json')); print(d.predict(np.zeros((2,150)), **cfg)['position'])"
```

## Immutable original sources and SHA-256

All packaged evidence rows and solver files are projected or copied verbatim from immutable sources (`main` `4c8fc35` and the local archive `finish-frane/force/1.15`):

| Source (relative / logical origin) | SHA-256 | Role |
|---|---|---|
| `1.15/code/detector.py` | `8e0a83d6a5459f46c86142e3d0b0215ccca452b0b1eaca100ae53273862935fd` | Portable physics-posterior detector (verbatim in `solver/`) |
| `1.15/code/detector_config.json` | `108eda242f38d23df84574a13c52e12ed7f186103f0f884f766d1e4d14aa2820` | Frozen detector hyperparameters (verbatim in `solver/`) |
| `1.15/code/analysis.py` | `de5adb178f00ca013f18baead6ff1c99553cb015ca4a690d0013f8947334ad11` | Portable `NHF_DIR` real-map evaluator (verbatim in `solver/`) |
| `1.15/code/config.json` | `368578eed08575c405ee57303f1d005cfe5dfca832b7c00f3b93febc3e4abc14` | Frozen candidate selection config (verbatim in `solver/`) |
| `1.15/code/summarize.py` | `fc1bcaa351546febeda826e29e45ac6a8f7c59ac6cc1f0d7595a3c9a85190c94` | Row-block bootstrap & summary script (verbatim in `solver/`) |
| `1.15/code/contact.py` | `51b1eae65653b244cac24317c312bf9044e6415e4a371e1ea6e6e900ded17dd9` | Optional learned comparator interface (verbatim in `solver/`) |
| `1.15/code/requirements.txt` | `62668f6c0feb75f040fcd9c687628f4dd0163d24eb00e1a00423f29871603033` | Dependency list (verbatim in `solver/`) |
| `1.15/code/per_map_final.json` | `7297c7b0a65b8bdabdc481c52461fdfb44378bd1cfa9792ac809755119d2380d` | Original 6 held-out real-map results (projected to `evidence_real_maps.csv`) |
| `1.15/code/FINAL_SUMMARY.json` | `01a2ffc8c8d80e7ed82ed5507d4a2148382e836d284c1fc9cf3eb933ec65ab00` | Original held-out summary & bootstrap CI cross-check |
| `1.15/code/FINAL_RESULTS.json` | `53f0c93ca282941237c56d5e4eb9032fe6a28e2f9ae3b447bcae42f784ab9aad` | Original 1,500-curve simulation results (projected to `evidence_simulation.csv`) |
| `1.15/code/REALISM_SUMMARY.json` | `55a17024a1c99f77a654547d2f4c072536b9419a0ce1e3c16477e37f38fdde82` | Original 3-round realism classifier results (projected to `evidence_realism.csv`) |
| `1.15/code/development_summary.json` | `61a3ff13df3adc0ed1060c5a80eaa498ecd0c57ddceab4eca31c7f60d27d6f42` | Original 3-map development gates (projected to `evidence_development.csv`) |
| `1.15/code/model.npz` *(excluded)* | `4d5eb97f5738acf17c80177b3cf94b0bc6ef5ece89ca9c732279c95171fb9163` | External neural comparator weights (not distributed here) |

## Verification scope and limitations

- Offline replay verifies integrity and exact arithmetic against the saved per-map, per-family simulation, realism-round, and development-gate rows; it does not load `.nhf` files or `model.npz`.
- Real WaveMode curves have no ground-truth contact labels; registered forward/backward height mismatch measures height repeatability only, not absolute contact accuracy.
- Simulation (MAE 2.66 vs 6.42 samples) and real repeatability (3.84 vs 1.43 nm) are distinct endpoints; the realism classifier achieved 100.0% balanced accuracy in round 3, showing a large real-vs-simulated domain gap.
- Five of six held-out maps (`P23a, P23c, P22b, P23b, P22d`) come from repeated scans of one PS-LDPE film and are not independent films; `P23a` registration shift `(0, 5)` hits the `+-5 px` search limit.
- Earlier v3 example extraction hashed withheld file bytes without decoding or scoring those curves.
