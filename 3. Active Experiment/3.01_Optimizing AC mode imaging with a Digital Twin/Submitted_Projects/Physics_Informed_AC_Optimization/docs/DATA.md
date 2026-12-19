# Data and reproduction

[Back to the submission](../README.md)

The organizer provides the [SmartAFM digital twin](https://smartafm.com/). The experiments generate measurements through its authenticated API. There is no public raw dataset URL in this project. Judges can use their own authorized account. No key is required for the reports, tests or walkthroughs.

## What this checkout contains

- Per-experiment scores, summary tables and rendered figures. The figures show processed comparisons. The underlying height arrays, raw force channels, simulation responses, logs and local account files are excluded.
- The frozen C5 estimator and its [operating points](../results/c5x/model/final.json). The legacy [tip calibration tables](../afmac/tip_tables/) contain aggregate calibration values only. The loader accepts the original per-line format when available.
- Five executed walkthroughs with saved figures, offline demonstrations and statistics from the published CSVs. The longer lab notebook generators in `scripts/make_c*x_notebook.py` require the original local experiments. They are not needed for judging.

Reports describe the full experiments. Paths to individual runs, logs, offline analyses and historical notebooks in those reports refer to the original experiment workspace. Published links point to the files included here. The Windows launcher `py -3.14` in the reports can be replaced by `python` in the activated environment.

## Reproducing experiments

Use a separate working copy to regenerate results. The benchmark harnesses reset simulated sample settings and analysis scripts can replace local summaries. Some older utilities start experiments immediately on execution. For the mounted sample, use only the five commands in the [README](../README.md).

The following commands preview experiment lists offline. Running them without `--dry-run` consumes simulator time and changes the account's settings.

```sh
python scripts/c1x_benchmark.py --set dev --dry-run
python scripts/c2x_benchmark.py --set blind2 --dry-run
python scripts/c3x_benchmark.py --set blind --dry-run
python scripts/c4x_benchmark.py --set dynamic --dry-run
python scripts/c5x_calibrate.py --set cal1 --dry-run
```

Run one experiment at a time. Each harness writes into its own local results directory. The original [benchmark](../scripts/benchmark.py) produces `results/bench/` for analyses that reuse baseline runs. C1–C4 analysis scripts consume the individual run JSON files. The public CSVs summarize those runs and cannot reconstruct pixel-level data. The historical [audit](../scripts/audit_saved.py) also needs archived benchmark versions. For C5 the [calibration script](../scripts/c5x_calibrate.py) generates training measurements and the [blind harness](../scripts/c5x_blind.py) separates labels from inference. Use the supplied model for the reported configuration. Retraining with the model builder's default arguments alone does not reproduce all deployed operating points.

The benchmark scripts use relative paths anchored to this repository. Run commands from the checkout root. Raw runs and regenerated reports in the working results tree stay local unless explicitly added. Never commit credentials, run dumps or unreviewed logs.
