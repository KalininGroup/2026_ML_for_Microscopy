# Microscope Minds

**Interpretable Decision Forensics for Language-Model-Guided Microscopy**

Machine Learning for Microscopy Hackathon 2026 — Challenge 1.3: Decision-Making Forensics

## Overview

In this project, I investigate whether interpretable visual features can predict the microscopy patches selected by GPT. The approach combines statistical image descriptors, Fourier analysis and language-grounded visual features with regularized conditional-choice models.

The experiments use three GPT decision traces and seven simulated traces, each containing 100 decisions among 20 candidate patches. Training, validation and testing follow a chronological 60/20/20 split.

## Main results

| Experiment | GPT top-1 accuracy |
|---|---:|
| Uniform random choice | 5.0% |
| Original validation-selected model | 40.0% (24/60) |
| Cross-trace transfer | 5.0% (3/60) |
| Statistics only (matched CLIP experiment) | 35.0% |
| Statistics + CLIP residuals | 41.7% (25/60) |

On the simulated traces, the original model achieves 72.1% accuracy (101/140). The results suggest that simple visual features contain useful information about within-trace decisions, but do not establish transferable GPT preferences. Extensions beyond the original experiment are exploratory.

## Repository structure

- `forensics/run.py` — Feature extraction, conditional-choice modelling and chronological evaluation.
- `Microscope_Minds_Reproduce.ipynb` — Extended analyses: cross-trace transfer, randomized-label controls, feature ablations, robustness and calibration, Fourier refinement, Bayesian reward dynamics and CLIP residuals.
- `results_forensics/` — Evaluation metrics, predictions, learned coefficients, CLIP similarity caches and supplementary figures.
- `requirements.txt` — Python dependencies.

## Reproducing the experiments

### 1. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 2. Obtain the data

The decision traces are distributed through the [official hackathon repository](https://github.com/KalininGroup/2026_ML_for_Microscopy) and the [Challenge 1.3 dataset folder](https://drive.google.com/drive/folders/16W7cHBUQkrmhtqxD47n8h-u4enUifmn6).

Place the three GPT and seven simulated trace pickle files directly in `forensics/data/`. Only load trusted organizer-provided pickle files. The original trace files are not included in this repository.

### 3. Run the initial experiment

```bash
python forensics/run.py --data forensics/data --out results_forensics
```

### 4. Run the extended analyses

Open `Microscope_Minds_Reproduce.ipynb` in Jupyter or Google Colab and execute the cells in order from the project directory.

A GPU is recommended for CLIP feature extraction. Precomputed prompt-similarity arrays are included for the original traces; these may be reused with the same data and ordering. The CLIP setup uses the OpenAI-pretrained ViT-B/32 QuickGELU model via [OpenCLIP](https://github.com/mlfoundations/open_clip).

The included results were generated in Google Colab. Package versions were not pinned, so small numerical differences may occur. Back up the results directory before rerunning, because the notebook may overwrite existing outputs.

## Evaluation notes

The random-label control independently samples uniform candidate indices over 100 repetitions; it is not a chronology-preserving permutation test. Split-half coefficient similarity uses a common training-block feature scale. The temporal-gap analysis excludes two decisions at the beginning of each evaluation block, while the final model still uses the first 80 steps. With three real traces and an already inspected held-out set, the extended results require independent validation.

## Data and model credits

- Decision-trace data: organizers of the 2026 Machine Learning for Microscopy Hackathon, Challenge 1.3.
- Pretrained vision-language encoder: OpenAI CLIP, accessed through OpenCLIP.
