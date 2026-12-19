# Project structure

```
dataset/            organizer data (scan + 10 decision traces), unchanged
task/               organizer brief and starter notebook
dataset_preview/    generated previews of the data and the feature table
docs/research/      report.md – the write-up
notebooks/          solution.ipynb – walkthrough with live code and figures
results/
  final/            final results, figures and saved models
  experiments/      outputs of the supporting experiments
  cache/            cached CNN scores (and window features, regenerable)
src/
  data/             loading.py (scan, traces, candidate positions), feature_table.py, window_grid.py
  features/         patch.py (patch features), sets.py (named feature sets)
  models/           choice.py (softmax choice model, CV, metrics), selection.py, standardize.py,
                    black_box.py (boosting, CNN), reward_model.py, cnn_model.py, cache.py
  pipelines/        final_analysis.py (main results), round1.py (first analysis), run_all.py
  experiments/      one script per supporting analysis
  visualization/    style.py; previews/ (dataset_preview/); figures/ (final figures)
  tools/            predict.py (predict new traces)
tests/              tests of the core computations
```

## Entry points (run from the repo root)

| Command | Output |
|---|---|
| `python -m src.pipelines.run_all` | everything below, in order (~40 min, CPU) |
| `python -m src.visualization.previews.patch_stats` | feature table, `dataset_preview/stats/` |
| `python -m src.data.window_grid` | features of every scan window (for reward maps) |
| `python -m src.pipelines.final_analysis` | `results/final/` |
| `python -m src.experiments.<name>` | `results/experiments/` |
| `python -m src.tools.predict trace.pkl --agent <trace>` | predictions for a new trace |
| `python -m pytest tests` | tests |

## Layering

`data`, `features` and `models` are the library; `pipelines`, `experiments`, `visualization` and `tools` build on them and never on each other's scripts. Every script has a `main()` and is run with `python -m`.
