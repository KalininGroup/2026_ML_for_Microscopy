# Grain Segmentation in HfO₂-Based Thin Films Using Scanning Dielectric Microscopy

**Project 1.17 · Team Kim · Machine Learning for Microscopy Hackathon 3** · License: [MIT](LICENSE)
Challenge provided by Prof. Yunseok Kim (Sungkyunkwan University).

This repository contains the code for a label-free and weakly supervised pipeline. It segments **candidate grain regions** in HZO, HfO₂ and ZrO₂ thin films from scanning-probe images: AFM topography, the AFM error signal, and scanning dielectric microscopy (SDM) amplitude and phase. The repository also contains the protocol used to evaluate the pipeline.

> **Scope of the evidence.** No ground-truth grain maps exist for the real films. On real data the pipeline therefore measures **consistency**, not accuracy: how reproducible the candidate regions are across scan directions and across two independent acquisitions. Accuracy is measured only on a synthetic benchmark with known boundaries. Segmented regions are candidate grain regions, not physically verified grains.

---

## 1. Problem and objective

Grain size and grain-boundary density are physically relevant descriptors of HfO₂-based ferroelectric films. In Hf₁₋ₓZrₓO₂ (HZO), surface energy, and therefore grain size, is one of the factors proposed to stabilise the ferroelectric orthorhombic phase. Measuring grains from scanning-probe images is hard for three reasons:

- grains of a few tens of nanometres give only about 0.5 nm of height contrast, close to the scan noise;
- there are no annotated reference masks;
- only a small number of fields is available.

The challenge asks us to:

1. segment grains from AFM topography, the error signal and SDM amplitude/phase;
2. identify which imaging channels are effective;
3. compare candidate grain sizes across compositions.

The objective of this code base is to answer these questions with quantitative, leakage-controlled evidence. The evidence separates measured consistency from accuracy.

## 2. Technical approach

```
 SmartScan TIFFs ──► physical values ──► scan diagnostics ──► reconstruction track ──► segmentation track ──► evaluation
 (SDM + PFM,         (float32 × gain,    (Forward/Backward    R0–R5                   S0–S7, v1–v3         synthetic truth +
  Forward/Backward)   flipped, nm)        lag, noise,                                                       3-fold position
                                          registration)                                                     cross-fitting + bootstrap
```

- **Physical values.** Images are read from the float32 grid in TIFF tag 50434, multiplied by the header gain and flipped vertically. Topography is converted from µm to nm. The 8-bit previews are not used because they saturate.
- **Reconstruction track (R0–R5).** The Forward and Backward (trace/retrace) scans are combined:
  - R0: the measured scan;
  - R1: row-median correction;
  - R2: sub-pixel registered, lag-corrected Forward/Backward average;
  - R3: a structured blind-spot U-Net;
  - R4: a SPIDER-inspired Noise2Noise U-Net trained on lag-corrected trace/retrace pairs;
  - R5: R4 with a reliability gate.

  Reconstructed images are always labelled "Reconstructed, not measured data."
- **Segmentation track (S0–S7).** Topography (optionally with extra channels) is segmented into candidate grain regions:
  - S0: the frozen classical watershed baseline v0;
  - S1/S2: k-means and Gaussian-mixture clustering of pixel features;
  - S3/S4: DINOv2 ViT-S/14 self-supervised features;
  - S5: SAM 2.1 prompted with v0 markers;
  - S6: a hybrid of k-means on R2;
  - S7: a small U-Net trained only on generated synthetic masks.

  Versions v1–v3 add test-time augmentation, fusion of scan directions, and a size prior to v0.
- **Evaluation.**
  - *Synthetic benchmark:* 360 Voronoi images whose noise, lag and blur levels match measured scan statistics. Parameters are selected on development seeds only and frozen (`configs/label_free/phase5_frozen.json`) before a single held-out evaluation.
  - *Real data:* 3-fold position cross-fitting; fold *k* holds out Position *k* of every material, and a programmatic leakage guard checks it. Two consistency measures are computed: Forward/Backward repeatability, and SDM-vs-PFM cross-acquisition agreement (boundary IoU minus chance).
  - *Uncertainty:* a 5000-sample position bootstrap that also redraws the registration shift.

## 3. Repository structure

```
projects/1.17_HZO_Grain_Segmentation/
├── README.md
├── LICENSE                     MIT License (original project code and documentation)
├── requirements.txt              core dependencies (classical pipeline, tests)
├── requirements-grainfuse.txt    pinned environment for the label-free / deep-learning pipeline
├── configs/
│   ├── config.yaml                       exploration and preprocessing settings
│   ├── phase3b_baseline_config.yaml      classical segmentation grid (defines v0 = watershed_s1_d9_min16)
│   └── label_free/
│       ├── evaluation_splits.yaml        seed blocks, cross-fitting folds, registration policy
│       ├── synthetic_benchmark.yaml      synthetic generator and degradation model
│       ├── reconstruction_track.yaml     R0–R5 protocol
│       ├── segmentation_track.yaml       S0–S7 / v1–v5 protocol and acceptance rule
│       ├── phase5_frozen.json            parameters frozen on synthetic development data
│       ├── v0_freeze.json                SHA-256 freeze record of the v0 baseline code
│       └── CONFIG_SHA256SUMS.txt         hashes of the configuration and requirement files
├── src/
│   ├── smartscan_io.py           SmartScan TIFF reader (physical values, units, gain)
│   ├── data_loader.py, preprocessing.py, channel_analysis.py, visualization.py
│   ├── segmentation/             classical methods, marker refinement, boundary analysis, runners
│   ├── label_free/               reconstruction, segmenters, metrics, networks, DINOv2 / SAM wrappers
│   ├── synthetic/benchmark.py    synthetic Voronoi benchmark generator
│   └── evaluation/crossfit.py    position cross-fitting folds and leakage guard
├── scripts/                      command-line entry points (see Section 6)
├── tests/                        automated test suite (pytest)
├── extended/                     supplementary analyses (channel transfer, external benchmarks, adaptive pilot)
└── docs/figures/                 phase_h_analysis.py, phase_h_data_import.py: frozen v0 analysis and data-import code
```

The two scripts in `docs/figures/` are part of the frozen v0 baseline. They stay at their recorded paths because their SHA-256 hashes are stored in `configs/label_free/v0_freeze.json`.

### Main modules

| Module | Purpose |
| --- | --- |
| `src/smartscan_io.py` | Reads SmartScan TIFFs: float32 grid × header gain, vertical flip, unit metadata |
| `src/segmentation/physical_runner.py` | Runs the classical grid on physical-value images for every material, position, channel and direction |
| `src/segmentation/watershed_methods.py`, `threshold_methods.py` | Marker-controlled watershed, Otsu and adaptive thresholding |
| `src/segmentation/marker_refinement.py`, `boundary_core.py` | Marker refinement, weak-boundary merging, boundary maps and stability |
| `src/label_free/realdata.py` | Read-only loader for the organizer dataset (material, position, modality, channel, direction) |
| `src/label_free/recon_basic.py` | R1/R2 reconstructions, lag estimation, reliability score, noise estimate |
| `src/label_free/nets.py` | Small U-Net, Noise2Noise / structured blind-spot training, S7 boundary network |
| `src/label_free/segmenters.py`, `experiments.py` | S0–S7 and v1–v3 segmenters behind a single `run_method` interface |
| `src/label_free/features.py`, `dino.py`, `sam.py` | DINOv2 feature model (PCA + k-means) and prompted SAM 2.1 |
| `src/label_free/metrics.py` | Boundary F-score, boundary IoU minus chance, ARI, size distances, reconstruction metrics |
| `src/synthetic/benchmark.py` | Deterministic synthetic generator (Voronoi cells, grooves, correlated noise, lag, blur) |
| `src/evaluation/crossfit.py` | 3-fold position folds and `assert_no_leakage` |

## 4. Requirements and installation

Tested on Linux with Python 3.12, CPU only (no GPU required).

**Classical pipeline and tests:**

```bash
cd projects/1.17_HZO_Grain_Segmentation
python3 -m venv .venv
.venv/bin/python -m pip install --upgrade pip
.venv/bin/python -m pip install -r requirements.txt
```

**Full label-free pipeline (pinned; includes CPU PyTorch, DINOv2 and SAM 2.1):**

```bash
bash scripts/setup_grainfuse_env.sh
```

The script:
- creates `~/venvs/grainfuse` with CPU-only PyTorch 2.14.1 and `requirements-grainfuse.txt`;
- clones the official DINOv2 and SAM 2 code at pinned commits into `~/models/grainfuse/src/`;
- downloads the public ViT-S/14 and SAM 2.1 Hiera-Tiny weights into `~/models/grainfuse/weights/` and records their SHA-256.

Nothing is written inside the repository. Model weights and trained checkpoints are excluded from version control (`*.pt`, `*.pth`).

## 5. Configuration and data

**Dataset.** The organizer dataset is **not included** in this repository and must not be redistributed. Participants obtain it from the challenge organizers' hackathon repository (organizer commit `f4c949c`). The code expects the data at:

```
<repository root>/2026_SKKU_Hackathon/organizer_upload_f4c949c/
    <HZO|HfO2|ZrO2>/Position <1|2|3>/<SDM|PFM>/*_<Channel>_<Forward|Backward>_*.tiff
```

A symbolic link at this location is sufficient. Raw files are opened read-only and are never modified.

**Pretrained models** are expected under `~/models/grainfuse/`, as created by `scripts/setup_grainfuse_env.sh`.

**Outputs** are written under `results/`, which is git-ignored. Runners refuse to overwrite an existing output folder, and evaluation blocks can be run only once.

**Parameters.** All protocol settings are in `configs/label_free/*.yaml`. The parameters selected on synthetic development data are in `phase5_frozen.json`. No parameter is tuned on held-out synthetic data or on real data. The configuration files contain no credentials or personal information.

## 6. Running the pipelines

Run all commands from `projects/1.17_HZO_Grain_Segmentation/`. `PY` denotes the environment's interpreter, for example `PY=~/venvs/grainfuse/bin/python`.

### 6.1 Synthetic benchmark (no restricted data needed)

```bash
$PY scripts/generate_synthetic_benchmark.py results/phase4_synthetic     # 360 samples, deterministic seeds
$PY scripts/verify_synthetic.py results/phase4_synthetic                 # regenerate and compare array hashes
# segmentation on the development block (parameter search allowed here only)
$PY scripts/run_synthetic_segmentation.py development S0,S1,S2 results/phase5/syn_seg/development/classical.csv
$PY scripts/train_s7_unet.py 800                                         # S7: trained on synthetic seeds 5000-5999 only
$PY scripts/freeze_phase5.py                                             # writes phase5_frozen.json (refuses to overwrite)
# one-shot evaluation of a frozen configuration on the held-out block
$PY scripts/run_synthetic_segmentation.py held_out S0,S1,S6,S7 results/phase5/syn_seg/eval/held_out.csv \
    --frozen configs/label_free/phase5_frozen.json
```

Available blocks are `development`, `held_out`, `robustness`, `scale_20nm`, `scale_48nm`, `stress_row_streak_dev` and `stress_shared_noise_dev`. Methods are given as a comma-separated list (`S0`–`S7`, `v1`–`v3`). S3, S4 and S6 require cached DINOv2 features (`scripts/extract_dino_features.py synthetic`).

### 6.2 Reconstruction track

```bash
$PY scripts/run_reconstruction.py train-syn                 # R3/R4 on synthetic development pairs
$PY scripts/run_reconstruction.py train-real --fold 1       # per-fold models on real training positions (requires the dataset)
$PY scripts/run_reconstruction.py eval-syn held_out
$PY scripts/run_reconstruction.py eval-real
```

`scripts/run_training_chain.sh` runs the training steps in sequence and is resumable.

### 6.3 Real-data segmentation and consistency analysis (requires the dataset)

```bash
$PY scripts/extract_dino_features.py real
$PY scripts/run_real_segmentation.py S0,S1,S6,S7                        # 3-fold position cross-fitting
$PY scripts/run_real_segmentation.py S1 --variant S1_amp --channels amp # channel-effectiveness test
$PY scripts/analyze_real_segmentation.py S0,S1,S6,S7 --base S0          # repeatability, cross-acquisition, bootstrap
$PY scripts/final_analysis.py                                           # consolidated tables and figures (local output)
```

### 6.4 Classical baseline (v0) and its freeze check

```bash
PYTHONPATH=$PWD $PY -m src.segmentation.physical_runner \
    --data-root ../../2026_SKKU_Hackathon/organizer_upload_f4c949c \
    --output-dir results/phase_h_runs/physical_v1 \
    --source-commit f4c949c9e2e7ceaceb23821b2ec56145f13abd5b
$PY scripts/verify_freeze.py --check configs/label_free/v0_freeze.json --reproduce
```

`--check` verifies the SHA-256 of every frozen v0 file. `--reproduce` regenerates four stored v0 masks and compares them bit for bit.

### 6.5 Supplementary analyses (`extended/`)

These analyses come from an earlier project stage:
- `extended/transfer/`: per-channel transfer across materials and positions, on the original 36-image SDM release;
- `extended/external_validation/`: public external benchmarks (TBM and UO₂ archives from Zenodo; see `config.json`);
- `extended/adaptive_pilot/`: an exploratory adaptive-routing pilot.

Each script takes the project directory or the cache location as its argument. The external archives are not downloaded automatically.

## 7. Tests and validation

```bash
$PY -m pytest tests -q
```

The suite covers:
- the SmartScan reader;
- classical segmentation and marker refinement;
- the synthetic generator (determinism, seed disjointness, connectivity);
- cross-fitting leakage guards;
- reconstruction and segmentation metrics;
- network training on toy inputs;
- configuration consistency;
- the v0 freeze record.

Tests that need the organizer dataset or locally generated results are skipped automatically when those files are absent.

## 8. Limitations and reproducibility notes

- **No real ground truth.** Real-data scores are consistency measures. Higher consistency does not imply correct boundaries. PFM is a second acquisition, not a reference.
- **Synthetic realism.** The synthetic benchmark encodes our assumptions about grain shape and noise. S7 is trained on the same generator, so its synthetic score is in-distribution.
- **Small sample.** Three positions per material allow descriptive intervals, not composition rankings.
- **Calibration.** Lengths use the organizer-stated scan size (0.5 µm / 256 px ≈ 1.953 nm/px). Registration between acquisitions is integer-pixel, with ±1–2 px uncertainty propagated in the bootstrap.
- **Compute.** All results were produced on a CPU-only laptop with reduced training budgets (single networks, short training). SAM 2.1 was evaluated on a subset because of its runtime.
- **Determinism.** Synthetic data regenerate bit-identically from their seeds. Network training on CPU is seeded, but floating-point results can differ slightly across hardware and library versions.

## 9. References and third-party software

1. Pan, Y., Scheuring, S. et al. SPIDER: self-supervised denoising of AFM trace/retrace data. *Nature Communications* 17, 9955 (2026). https://doi.org/10.1038/s41467-026-76973-8
2. Oquab, M. et al. DINOv2: Learning Robust Visual Features without Supervision. arXiv:2304.07193 (2023). Code and weights: https://github.com/facebookresearch/dinov2 (Apache-2.0)
3. Ravi, N. et al. SAM 2: Segment Anything in Images and Videos. arXiv:2408.00714 (2024). Code and weights: https://github.com/facebookresearch/sam2 (Apache-2.0)
4. Lehtinen, J. et al. Noise2Noise: Learning Image Restoration without Clean Data. arXiv:1803.04189 (ICML 2018).
5. Krull, A., Buchholz, T.-O., Jug, F. Noise2Void — Learning Denoising from Single Noisy Images. arXiv:1811.10980 (CVPR 2019).
6. Broaddus, C. et al. Removing structured noise with self-supervised blind-spot networks. ISBI 2020. https://doi.org/10.1109/ISBI45749.2020.9098336
7. Ronneberger, O., Fischer, P., Brox, T. U-Net: Convolutional Networks for Biomedical Image Segmentation. MICCAI 2015.
8. Böscke, T. S. et al. Ferroelectricity in hafnium oxide thin films. *Applied Physics Letters* 99, 102903 (2011). https://doi.org/10.1063/1.3634052
9. Materlik, R., Künneth, C., Kersch, A. The origin of ferroelectricity in Hf₁₋ₓZrₓO₂: A computational investigation and a surface energy model. *Journal of Applied Physics* 117, 134109 (2015). https://doi.org/10.1063/1.4916707
10. Fumagalli, L., Ferrari, G., Sampietro, M., Gomila, G. Dielectric-constant measurement of thin insulating films at low frequency by nanoscale capacitance microscopy. *Applied Physics Letters* 91, 243110 (2007). https://doi.org/10.1063/1.2821119
11. van der Walt, S. et al. scikit-image: image processing in Python. *PeerJ* 2, e453 (2014). Pedregosa, F. et al. Scikit-learn: Machine Learning in Python. *JMLR* 12, 2825–2830 (2011).

The pipeline also uses NumPy, SciPy, pandas, tifffile, OpenCV, Matplotlib, PyYAML and PyTorch under their respective open-source licenses.

## 10. Data, results and documents

The organizer-provided TIFF data, all data-derived outputs, and the final research report are **not part of this repository**. The data-derived outputs are masks, reconstructions, real-data tables and real-data figures; the final report contains real-data results. The code runs on user-supplied SmartScan TIFFs placed as described in Section 5.

## 11. License

The original code and documentation of Project 1.17 are released under the [MIT License](LICENSE).
Copyright (c) 2026 Team Kim (Umar Farooq, Artem, Adewunmi Olaniyi).

The MIT License covers only material the team has the right to license:
- **Organizer data.** The organizer-provided SmartScan data and other challenge materials are not covered. The team claims no ownership of them, and this license grants no right to redistribute them.
- **Third-party software and models.** DINOv2, SAM 2, PyTorch and the Python libraries listed above remain under their own licenses. `scripts/setup_grainfuse_env.sh` downloads them from their official sources and does not redistribute them.
- **Published methods.** Attribution for the referenced methods (Section 9) applies independently of this license.
