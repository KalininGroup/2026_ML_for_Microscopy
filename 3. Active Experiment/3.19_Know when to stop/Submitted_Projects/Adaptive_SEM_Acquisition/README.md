# Adaptive SE for Microscopy Hackathon 3

Adaptive SE estimates the eutectic-carbide area fraction in high-chromium cast iron SEM images. It begins with a low-dwell BSE view and requests a low-dwell SE view when its image-based routing rule calls for one. The repository contains the runnable method, processed image subset, evaluation outputs, and an English benchmark report.

## Quick start

Use Python 3.10 or newer. From the repository root:

```powershell
python -m pip install -r requirements.txt
python code/run.py data/processed --out results/new_run --seed 17
python verify_project.py
```

The run writes `roi_results.csv`, `routes.csv`, and `summary.json` to `results/new_run/`. The reference seed-17 output is in `results/example_seed17/`.

## Repository layout

| Path | Contents |
|---|---|
| `code/` | Inference, model fitting, evaluation, budget analysis, and timing scripts |
| `data/processed/` | Twelve regions, 48 registered BSE/SE views, reference labels, and metadata |
| `results/example_seed17/` | Example output from the main evaluation command |
| `results/recomputed/` | Twenty-seed evaluation tables and acquisition-budget tables |
| `results/reference/` | Stored comparison and reference artifacts |
| `results/timing/` | Recorded inference-time measurements |
| `reports/` | English benchmark PDF and plot |
| `docs/` | Method and reproduction instructions |

See [Method](docs/METHOD.md), [Running the analysis](docs/RUNNING.md), and [Data source](DATA_SOURCE.md).
