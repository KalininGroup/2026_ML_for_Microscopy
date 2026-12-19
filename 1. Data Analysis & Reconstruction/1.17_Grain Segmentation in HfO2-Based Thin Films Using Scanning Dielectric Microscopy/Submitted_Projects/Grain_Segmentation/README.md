# Grain Segmentation in HfO₂-Based Thin Films Using Scanning Dielectric Microscopy

**Team Kim · Project 1.17 · [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/)**<br>
Team members: Umar Farooq, Artem, Adewunmi Olaniyi<br>
Challenge provided by Prof. Yunseok Kim (Yunseok Kim Group, Sungkyunkwan University)

[**Project code and documentation →**](projects/1.17_HZO_Grain_Segmentation/) · [Representative result](#representative-segmentation-result) · [Key findings](#key-findings) · [Installation](#installation-and-reproduction) · [License](#license)

We compare label-free and weakly supervised methods for segmenting **candidate grain regions** in HZO, HfO₂ and ZrO₂ thin films. The images are AFM topography, the AFM error signal, and scanning dielectric microscopy (SDM) amplitude and phase. A reproducible, leakage-controlled protocol measures what unlabelled scanning-probe data can and cannot support. No ground-truth grain maps exist for these films, so real-data results are reported as **consistency** and accuracy is measured only on a synthetic benchmark.

---

## Project navigation

| Where | What |
| --- | --- |
| [`projects/1.17_HZO_Grain_Segmentation/`](projects/1.17_HZO_Grain_Segmentation/) | The project: code, configurations, tests and the [detailed README](projects/1.17_HZO_Grain_Segmentation/README.md) |
| [`src/label_free/`](projects/1.17_HZO_Grain_Segmentation/src/label_free/) | Reconstruction (R0–R5), segmenters (S0–S7), metrics, networks |
| [`src/synthetic/`](projects/1.17_HZO_Grain_Segmentation/src/synthetic/) | Synthetic Voronoi benchmark with known boundaries |
| [`src/evaluation/`](projects/1.17_HZO_Grain_Segmentation/src/evaluation/) | 3-fold position cross-fitting and leakage guard |
| [`scripts/`](projects/1.17_HZO_Grain_Segmentation/scripts/) | Command-line entry points for every experiment |
| [`configs/label_free/`](projects/1.17_HZO_Grain_Segmentation/configs/label_free/) | Pre-registered protocol, frozen parameters, hash records |
| [`tests/`](projects/1.17_HZO_Grain_Segmentation/tests/) | Automated test suite (pytest) |

## Research problem and motivation

Ferroelectricity in HfO₂-based films requires stabilising a metastable orthorhombic phase. Surface energy, and therefore grain size, is one of the factors proposed to favour this phase in Hf₁₋ₓZrₓO₂ (HZO). Grain statistics are therefore a physically meaningful basis for comparing HZO, HfO₂ and ZrO₂ films. SDM adds nanoscale dielectric contrast to AFM topography, but whether that contrast marks grain boundaries in these films is an open question.

Three obstacles make the task hard:
- **Weak signal:** grains of a few tens of nanometres give about 0.5 nm of height contrast against 0.07–0.20 nm noise, and the noise is correlated along the fast scan axis.
- **No ground truth:** there are no annotated masks, and PFM is a separate measurement, not a reference.
- **Small sample:** with only nine fields, overfitting is easy to miss.

The challenge asks us to:
1. segment grains from AFM topography, the error signal and SDM amplitude/phase;
2. identify the effective channels;
3. compare grain sizes across compositions.

## Dataset and microscopy modalities

- **Fields:** three compositions (HZO, HfO₂, ZrO₂) × three positions; 0.5 µm scans at 256 × 256 px (about 1.95 nm/px).
- **Images:** 254 SmartScan TIFFs. Each field has an SDM acquisition and a PFM acquisition (topography, error signal, amplitude, phase), and each is scanned Forward and Backward (trace/retrace).
- **Values:** physical values are read from the float32 data (× header gain), not from the 8-bit previews, which saturate 6–9 % of pixels.

The dataset belongs to the challenge organizers. The project code does not redistribute it and runs on user-supplied SmartScan files.

## Methodology

```mermaid
flowchart LR
    A["Physical data<br/>float32 × gain<br/>SDM + PFM · Forward/Backward"] --> B["Diagnostics<br/>lag · noise · registration"]
    B --> C["Reconstruction<br/>R0–R5"]
    C --> D["Segmentation<br/>S0–S7 · v1–v3"]
    D --> E["Evaluation<br/>synthetic truth ·<br/>3-fold cross-fitting · bootstrap"]
```

**Reconstruction track (Forward/Backward pairs).**
- R0: the measured scan;
- R1: row-median correction;
- **R2:** registered, lag-corrected Forward/Backward average;
- R3: structured blind-spot U-Net (self-supervised);
- **R4:** SPIDER-inspired Noise2Noise U-Net on lag-corrected trace/retrace pairs;
- R5: R4 with a reliability gate.

Reconstructed images are labelled "Reconstructed, not measured data."

**Segmentation track.**
- **S0:** frozen classical watershed baseline (v0); v1–v3 add test-time augmentation, fusion or a size prior;
- **S1/S2:** k-means / Gaussian-mixture clustering on pixel features;
- S3/S4: DINOv2 ViT-S/14 features;
- S5: SAM 2.1 prompted by v0 markers;
- **S6:** k-means on R2;
- **S7:** a small U-Net trained only on generated synthetic masks.

**Evaluation design (pre-registered).**
- **Frozen baseline:** v0 was hashed before any comparison.
- **Synthetic benchmark:** 360 Voronoi images whose noise, lag and blur levels were measured on development fields. Parameters were chosen on development seeds only, and held-out data were scored once.
- **Real data:** 3-fold position cross-fitting with a leakage guard. Two consistency measures are reported: Forward/Backward repeatability, and SDM-vs-PFM cross-acquisition agreement (boundary IoU minus chance).
- **Uncertainty:** a 5000-sample position bootstrap that also redraws the registration shift.

## Representative Segmentation Result

![Project 1.17 Representative Segmentation Result](assets/results/project_1_17_result.png)

*Synthetic benchmark, held-out block (120 images with known boundaries).* The figure compares segmentation accuracy across methods:
- **Left:** boundary F-score at 1 px tolerance.
- **Right:** adjusted Rand index.
- **Methods:** the frozen classical watershed baseline S0 (grey), its variants v1–v3, and the label-free or weakly supervised segmenters S1–S4, S6 and S7 (S5, SAM 2.1, was scored on a 10-image subset only).
- **Dashed line:** a shifted-truth reference, a lattice of the correct cell size with no image information.

The synthetic-trained U-Net (S7) scores highest, but it is evaluated in-distribution. Pixel k-means (S1) and the k-means/reconstruction hybrid (S6) are the strongest training-free methods. These are **synthetic-benchmark accuracies**, not real-world accuracy. On the real films, outputs are candidate grain regions, not expert-validated boundaries, and are assessed by consistency metrics only (see below).

## Key findings

**Synthetic benchmark: accuracy against known boundaries** (120 held-out images).

| Method | Boundary F (2 px) | ΔF vs v0 (95 % CI) |
| --- | --- | --- |
| v0 (S0) classical watershed | 0.757 | — |
| S1 k-means | 0.850 | +0.093 (0.089–0.096) |
| S6 hybrid (k-means on R2) | 0.858 | +0.101 (0.098–0.105) |
| S7 synthetic-trained U-Net | 0.979† | +0.222 (0.219–0.225) |
| S3 DINOv2 | 0.441 | −0.316 |
| S5 SAM 2.1 | 0.731§ | −0.025 (−0.045 to −0.010) |

† In-distribution: S7 was trained on the same generator. § Paired 10-image subset.

**Real data: consistency, not accuracy** (9 cross-fitted fields).

| Method | Forward/Backward repeatability | SDM–PFM cross-acquisition |
| --- | --- | --- |
| v0 (S0) | 0.193 | 0.073 |
| S1 k-means | 0.246 | 0.094 |
| S6 hybrid | n/a (fused) | 0.102 |
| S7 U-Net | 0.281 | 0.110 |
| S5 SAM 2.1 | n/a | −0.001 |

- **Methods.** S1, S6 and S7 met every pre-registered acceptance criterion. Their paired real-data gains over v0 have bootstrap intervals that exclude zero: S1 +0.014 to +0.025, S6 +0.018 to +0.036, S7 +0.017 to +0.045. The v0 variants (v1–v3), GMM and both DINOv2 methods did not meet the criteria.
- **Channels.** Adding SDM/PFM amplitude or phase lowered k-means repeatability from 0.246 to 0.04–0.07. Adding the error signal also lowered cross-acquisition consistency (0.094 → 0.057). In this dataset, topography is the most effective channel.
- **Reconstruction.** R4 gave the best synthetic PSNR (34.9 dB vs 26.2 dB raw and 30.4 dB for R2) and the lowest real Backward-from-Forward prediction error (0.0185 vs 0.0249 nm²). However, it over-smooths and does not improve boundary recovery (0.745 vs 0.764 for R2).
- **Grain size.** The median candidate diameter is about 17 nm with S1/S6 but 30–34 nm with v0/S7. Materials differ by only a few nm within one method (S7: HZO 32.1, HfO₂ 32.6, ZrO₂ 29.4 nm). The algorithm, not the composition, dominates the size estimate.
- **Cost.** SAM 2.1 (42 s/image) and DINOv2 (10 s/image) brought no gain on a CPU. The recommended methods take under 1 s per image.

## Scientific limitations

- No real ground truth exists. Higher consistency does not mean correct boundaries.
- Only three positions per material are available, so materials are not ranked by composition.
- The synthetic generator encodes our assumptions, and S7 was trained on it.
- Training budgets were reduced on a CPU-only laptop (short training; SAM 2.1 evaluated on a subset).
- Registration between acquisitions is integer-pixel, with ±1–2 px uncertainty propagated in the bootstrap.

## Project structure

```
.
├── README.md                         this page
├── assets/results/                   published result figure (synthetic benchmark)
├── projects/
│   └── 1.17_HZO_Grain_Segmentation/  Team Kim project (MIT License)
│       ├── README.md                 detailed documentation
│       ├── LICENSE
│       ├── configs/  src/  scripts/  tests/  extended/
│       └── docs/figures/             frozen v0 baseline scripts
├── 2026_SKKU_Hackathon/              materials uploaded by the hackathon organizers
└── [ Channel Information ].txt       organizer channel notes
```

## Installation and reproduction

```bash
git clone git@github.com:imumarfarooq/Machine-Learning-for-Microscopy-Hackathon-3.git
cd Machine-Learning-for-Microscopy-Hackathon-3/projects/1.17_HZO_Grain_Segmentation

# core environment and tests
python3 -m venv .venv && .venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m pytest tests -q

# full label-free pipeline (CPU PyTorch, pinned DINOv2 and SAM 2.1)
bash scripts/setup_grainfuse_env.sh
PY=~/venvs/grainfuse/bin/python
$PY scripts/generate_synthetic_benchmark.py results/phase4_synthetic   # regenerates the 360-image benchmark
$PY scripts/verify_synthetic.py results/phase4_synthetic
```

The [project README](projects/1.17_HZO_Grain_Segmentation/README.md) gives the complete commands: synthetic benchmark, reconstruction, cross-fitted real-data segmentation, consistency analysis and the v0 freeze check. Real-data steps require the organizer dataset placed as described there.

## License

The Project 1.17 code and documentation in [`projects/1.17_HZO_Grain_Segmentation/`](projects/1.17_HZO_Grain_Segmentation/) are released under the [MIT License](projects/1.17_HZO_Grain_Segmentation/LICENSE), © 2026 Team Kim (Umar Farooq, Artem, Adewunmi Olaniyi).

The license does not cover organizer-provided datasets or materials, including `2026_SKKU_Hackathon/` and `[ Channel Information ].txt`. Third-party software and models (DINOv2, SAM 2, PyTorch and the Python libraries used) remain under their own licenses.

## Acknowledgements

The dataset and challenge were provided by the [Yunseok Kim Group](https://spm.skku.edu), Sungkyunkwan University, for the [Machine Learning for Microscopy Hackathon 3](https://kaliningroup.github.io/mic_hackathon_3/) (December 15–17, 2026). We thank Prof. Yunseok Kim, Minseung Park and the hackathon organizers.
