# Physics-Informed TEM Classification with Fewer Frames

**TEM-view Hackathon 2026 | Challenge 5: Sample, Instrument or Beam?**  
Hanieh Fasihy

## Overview

A change in a transmission electron microscopy (TEM) image can reflect genuine specimen behaviour, a microscope artifact or electron-beam-induced damage. We developed an interpretable, physics-informed machine learning framework to distinguish these origins using spatial, temporal and spectral evidence.

Our four-frame classifier outperformed the official five-frame baseline on labelled development data and independent abTEM simulations. It used **20% fewer recorded frames** and reduced the observed time span from **8 to 6 seconds (25%)**, offering a shorter fixed-budget decision without assuming that less observation always improves classification.

## Results

| Validation dataset | Metric | Baseline (5 frames) | Our model (4 frames) |
|---|---|---:|---:|
| 30 labelled development cases | Challenge score | 51.19 | **54.76** |
| 180 graphene abTEM sequences | Accuracy | 39.44% | **76.11%** |
| 720 multi-material V2 sequences | Accuracy | 37.78% | **50.56%** |
| 720 multi-material V4 sequences | Accuracy | 46.25% | **57.36%** |
| 720 multi-material V4 sequences | Macro-F1 (×100) | 42.85 | **56.26** |
| 540 challenge-matched V4 sequences | Challenge-like score | 47.14 | **76.01** |

On the balanced V4 benchmark, the four-frame model classified **413/720** sequences correctly, compared with **333/720** for the five-frame baseline — 80 additional correct classifications.

### Performance at equal frame counts on V4

| Frames | Official baseline accuracy | Frozen evidence model accuracy |
|---:|---:|---:|
| 2 | 34.44% | 32.92% |
| 3 | 41.94% | 35.42% |
| 4 | 45.00% | **57.36%** |
| 5 | 46.25% | 56.39% |

Development scores are retrospective means from 20 repetitions of stratified five-fold cross-validation. External synthetic evaluation uses a model frozen after training exclusively on the original development data. The 540-case challenge-matched panel uses permitted material constraints and contains only graphene as a contested specimen; its score is not the official held-out competition score.

## Methodology

The official dataset contains 90 TEM series, each comprising five 112 × 112 count images collected at 2 s intervals and matching stage positions. Only **30 labelled cases (10 per origin)** are used for model fitting. The remaining **60 unlabelled cases** are reserved for prediction.

We investigated 47 exploratory features before developing a 15-feature physical evidence model using regularised logistic regression (C = 0.1). Its evidence groups are:

- **Stage motion:** subpixel registration, residual drift and registration consistency.
- **Detector artifacts:** hot pixels, column defects and fixed-coordinate anomalies.
- **Optical changes:** spectral redistribution and anisotropy.
- **Structural change:** noise-normalised local residuals, persistence and progressive damage.

Separate classifiers handle chronological prefixes of 2–5 frames; the four-frame classifier receives no fifth-frame information. The permitted material priors are applied only at inference: UiO-66 is beam-only; Au, Si and SrTiO₃ are non-beam; graphene and apoferritin are unrestricted.

## Independent validation and physical discovery

We generated balanced abTEM benchmarks across **graphene, Au, Si and SrTiO₃**, each with 180 sequences, ten intervention mechanisms and three severity levels.

1. **V2 — Generalisation failure:** beam recall beyond graphene was just 1.11% (2/180) with five frames, motivating a physical investigation.
2. **V3 — Paired detectability experiment:** coarse-sampling aliasing created stage-dependent residuals that could obscure genuine structural damage. Ideal antialiasing reduced stage-only RMS residuals by **99.77% in Au, 99.39% in Si and 98.47% in SrTiO₃**. Damage exceeded stage-induced nuisance in 53/54 corrected conditions versus 0/54 point-sampled conditions.
3. **V4 — Fresh 720-case benchmark:** applying the corrected sampling procedure improved five-frame beam recall beyond graphene to **25.00% (45/180)** and graphene beam recall to 90% using the unchanged frozen classifier.

V3 isolates the effect of sampling under matched conditions. V4 also uses a different random seed, so differences in classification performance cannot be attributed entirely to antialiasing. Multi-material beam detection and unlogged drift remain challenging.

## Repository contents

Download and extract the [complete research package](TEM_Challenge5_Complete_Research_Package.zip). It contains:

| Component | Purpose |
|---|---|
| `tem_hidden_submission.py` | Original-data training and final hidden-case predictions |
| `tem_physics_evidence.py` | Physical feature extraction and classification |
| `tem_adaptive_stopping.py` | Prefix classifiers and physical stopping gates |
| `tem_abtem_multimaterial_v2.py` | Initial multi-material generation |
| `tem_abtem_multimaterial_v3.py` | Paired physical detectability experiment |
| `tem_abtem_multimaterial_v4.py` | Corrected 720-case benchmark generation |
| `tem_multimaterial_validation.py` | Frozen-model external validation |
| `baseline.py`, `score_origin.py` | Unmodified official algorithms |
| `adaptive_stopping_analysis_v2/` | Archived frozen model and configuration |
| `results/` | Predictions, baseline comparison, reliability audits and provenance |
| `reference_results/` | V4 results and figures, V3 diagnostics and development comparisons |
| `requirements_inference.txt`, `requirements_abtem.txt` | Dependency lists |
| `README_Research_Reproducibility.md`, `SHA256SUMS.txt` | Detailed reproduction instructions and checksums |

## Reproducing the research

### 1. Generate the final competition predictions

Obtain the original data from the [official challenge repository](https://github.com/Advanced-EM/TEM-view-hackathon-2026) and extract the research package into the Challenge 5 directory, alongside `data/cases.csv`, `data/dev_labels.csv` and `data/series/`.

```bash
python -m pip install -r requirements_inference.txt
python tem_hidden_submission.py --data data --out hidden_submission
```

To reproduce the separate five-frame comparison:

```bash
python tem_hidden_submission.py --data data --submission-frames 5 --out hidden_submission_5
```

Our primary submission is [predictions.csv](predictions.csv), containing **60 unique test cases** and the required columns `case,origin` (14 sample, 18 instrument, 28 beam). No hidden labels, pseudo-labels or class-count adjustments are used.

Official scoring requires the organisers' private truth:

```bash
python score_origin.py predictions.csv TRUTH.csv
```

### 2. Generate and validate the independent V4 benchmark

In the abTEM environment:

```bash
python -m pip install -r requirements_abtem.txt
python tem_abtem_multimaterial_v4.py --self-test
```

Optional smoke test (40 sequences; not the full benchmark):

```bash
python tem_abtem_multimaterial_v4.py --materials gr au si sto --smoke --out abtem_v4_smoke
python tem_multimaterial_validation.py --abtem abtem_v4_smoke --allow-smoke --out v4_smoke_validation
```

Generate all 720 V4 sequences using the recorded seed and corrected detector sampling:

```bash
python tem_abtem_multimaterial_v4.py --materials gr au si sto --seed 20261221 --detector antialias --plot --out abtem_v4_720
```

Evaluate the archived frozen model and the official baseline across all four frame budgets:

```bash
python tem_multimaterial_validation.py --abtem abtem_v4_720 --frozen-model adaptive_stopping_analysis_v2/frozen_stopping_model.joblib --plot --out multimaterial_validation_v4_720
```

The original challenge data and raw V4 images are not included in the research ZIP. If the pre-generated `abtem_v4_720.zip` is supplied separately, extract it and skip generation. Use new output directories when repeating experiments, and consult the manifests for historical software versions. The requirements files are dependency lists, not a fully pinned environment; only load trusted, compatible joblib files.

**Synthetic labels are used exclusively for external scoring, never for fitting the competition model.**

## Bonus criteria and limitations

Our four-frame audit estimates onset for 23/60 hidden cases and reports candidate mechanisms, including astigmatism-like changes, column defects and unlogged drift. These hypotheses remain unverified. The strict adaptive policy did not reliably stop early, so the demonstrated reduction is fixed four-frame inference, not validated case-specific stopping or measured dose saving.

Independent simulation improves the evidence for transfer across materials, but it does not establish real-microscope accuracy. Calibrated detector response, realistic radiation kinetics, charging, stray fields, contamination and real-TEM validation remain future work.

## Acknowledgements and licensing

The original data, baseline and scoring code are provided by the Advanced-EM TEM-view Hackathon 2026 organisers. The kit's supplied licence and copyright attribution (Roberto dos Reis) are included in `LICENSE_Organisers.md` within the research package. Independent image formation uses abTEM and ASE. The repository owner should designate the appropriate open-source licence for participant-authored research code.
