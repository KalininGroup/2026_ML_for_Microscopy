# Running the analysis

Run commands from the repository root after installing `requirements.txt`. Versions used to create the stored outputs are recorded in `versions.txt`.

```powershell
python code/run.py data/processed --out results/new_run --seed 17
python code/budgets.py results/recomputed
python code/time_infer.py data/processed results/new_timing
python code/create_report.py
python verify_project.py
```

`run.py` performs the three specimen-held-out folds for one seed. Use `--seed` to change the training-pixel sample and `--out` to select a new output directory. `budgets.py` reads the stored per-region results and updates the budget tables in the directory provided. `time_infer.py` measures inference tasks on the current machine.

`create_report.py` rebuilds the English PDF and PNG in `reports/` from the stored tables.

For a full twenty-seed recomputation, run `code/audit_full.py` from a separate working directory. It writes a `recomputed/` directory in the current working directory and takes the processed-data directory as its first argument. Its optional second argument points to stored nested results containing `estimates.csv`, `packed.npy`, and `outer_roi.csv`.

```powershell
python C:\path\to\repo\code\audit_full.py C:\path\to\repo\data\processed
```

The processed-data layout is `data/processed/index.json`, `images/<roi>__<view>.npy`, and `labels/<roi>.npy`. The 12 regions are grouped by specimen in every evaluation split.
