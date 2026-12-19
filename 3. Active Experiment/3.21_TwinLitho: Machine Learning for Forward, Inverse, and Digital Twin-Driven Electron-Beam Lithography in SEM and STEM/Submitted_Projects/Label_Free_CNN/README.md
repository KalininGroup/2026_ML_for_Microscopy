# Learning dose maps through the simulator

Submission for challenge 3.21 **TwinLitho** (Kenan Elibol, MPI-FKF) at the ML for Microscopy Hackathon 3, December 2026. Christian Querrey.

Given a target nanostructure, predict a bounded electron-dose map that prints it after simulated exposure and development. A small CNN, trained without labels through a differentiable copy of the simulator, reaches IoU 0.97 in 12 ms per layout; the supplied 35-step physics optimizer reaches 0.32 in 104 ms.

| Method | Held-out layouts | Unseen bowties | Process shift | 300 fresh layouts | Time per layout |
|---|---|---|---|---|---|
| Uniform dose | 0.129 | 0.652 | 0.003 | 0.124 | 0.01 ms |
| Physics optimizer, 35 steps (baseline) | 0.320 | 0.795 | 0.082 | 0.324 | 104 ms |
| Supplied ML (ridge regression) | 0.207 | 0.794 | 0.097 | 0.181 | 1.7 ms |
| Developed-pattern optimizer (this work) | 0.970 | 0.996 | 0.255 | 0.975 | 295 ms |
| **CNN (this work)** | 0.972 | 0.986 | 0.220 | 0.968 | 12 ms |
| CNN + 5 refinement steps (this work) | 0.976 | 0.993 | 0.221 | 0.974 | 29 ms |

Mean IoU. With the feedback extension (one simulated test exposure of a calibration mark on the shifted tool, reported separately), the process-shift score rises to 0.75 (CNN + 5 steps) and 0.94 (optimizer).

![Method comparison](results/figures/method_comparison.png)

- **Start here:** [SUMMARY.md](SUMMARY.md) (two pages).
- **Full report:** [REPORT.md](REPORT.md) (method, results, failure analysis, data use, digital twin).
- **Explanations:** [SOLUTION_CONDENSED.md](SOLUTION_CONDENSED.md) and [SOLUTION_EXPLAINED.md](SOLUTION_EXPLAINED.md).

The simulator, benchmark and baseline methods are from the organizer's repository, https://github.com/KenanElibol/TwinLitho (MIT License), and are used unchanged. Sections 1 to 8 of the notebook are the organizer's; sections 9 to 17 are this submission.

# Run instructions

## Contents

| File | Purpose |
|---|---|
| `TwinLitho_Challenge_CQuerrey.ipynb` | The organizer notebook (sections 1 to 8, unchanged simulator and scoring) plus this submission (sections 9 to 17) |
| `models/cnn_nominal.weights.h5`, `models/cnn_robust.weights.h5` | Trained CNN weights, loaded by section 12 |
| `results/benchmark_cquerrey.csv` | Per-layout results in the reference CSV format |
| `results/figures/` | All figures |
| `results/v2_cquerrey/` | Digital-twin outputs: JSON dose map, virtual recipe (JSON and CSV), drive result |
| `REPORT.md` | Method, reproduction, results, failure analysis, data use |
| `SUMMARY.md` | Two-page hackathon summary |
| `SOLUTION_EXPLAINED.md`, `SOLUTION_CONDENSED.md` | Step-by-step explanation of the solution, long and short |
| `requirements.txt`, `LICENSE` | Dependencies and license |

## Environment

- Python 3.11, NumPy 2.4, SciPy 1.17, Matplotlib 3.11, TensorFlow 2.21 (CPU), JupyterLab
- No GPU is needed.

```bat
conda create -n twinlitho-tf python=3.11 -y
conda activate twinlitho-tf
pip install -r requirements.txt
```

## Reproduce

The notebook is self-contained: it embeds the organizer's simulator (from commit `4c700eb` of their repository) and needs only the `models` folder next to it. From the repository root:

```bat
jupyter nbconvert --to notebook --execute --inplace --ExecutePreprocessor.timeout=6000 TwinLitho_Challenge_CQuerrey.ipynb
```

or open it in JupyterLab and choose Run, Run All Cells. The full run takes about 20 minutes on the hardware below and rewrites the CSV, figures and digital-twin files.

To retrain the CNNs instead of loading the weights, set `RETRAIN_CNN = True` in section 12 (about 17 minutes per network).

To run the development (validation-only) version of the benchmark, set `RUN_FINAL = False` in section 15.

## Seeds and splits

| Use | Families | Seeds | Process |
|---|---|---|---|
| Organizer ridge model training | lines, dots, rings | 0 to 11 | nominal |
| CNN training (no labels) | lines, dots, rings | 1000 to 1299 | nominal; robust CNN also gain ±10%, core ±15% |
| Validation (all tuning) | lines, dots, rings | 300 to 307 | nominal and three self-made shifts (`dev_shifts`) |
| Validation bowties | bowtie | 300 to 303 | same |
| Public: held-out layouts | lines, dots, rings | 100 to 103 | nominal |
| Public: unseen bowties | bowtie | 200 to 207 | nominal |
| Public: process shift | lines, dots, rings | 100 to 103 | dx 4, dy 0, gain 0.87, core 1.35 |
| Fresh layouts | lines, dots, rings | 400 to 499 | nominal |
| Fresh bowties | bowtie | 400 to 499 | nominal |
| Fresh process shift | lines, dots, rings | 400 to 499 | dx 1, dy 1, gain 0.91, core 1.28 |

Nominal process: SEM PMMA/Si preset with drift dx 2, dy −1 (gain 1.0, core 1.1 nm, halo 13 nm, fraction 0.18). Global seed `SEED = 2026`; TensorFlow seed 2026 for training.

## Timing protocol

Wall-clock time per layout for the whole dose prediction on one CPU process: for the CNN this includes computing the four input channels and the network pass; for hybrid methods it includes refinement. Training, the one-time process estimate of the feedback step (about 0.1 s) and forward scoring are outside the timer. The TensorFlow graph is built once before timing.

Hardware: Intel Core i7-10875H (8 cores, 16 threads, 2.3 GHz), 40 GB RAM, Windows 11, no GPU.
