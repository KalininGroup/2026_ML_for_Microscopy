# Reproducible Phase 1 environment

The Phase 1 analysis was executed with Python 3.13.3. Exact direct dependencies are pinned in
`requirements-phase1.txt`; an equivalent Conda specification is provided in `environment.yml`.

## Recreate with `venv`

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements-phase1.txt
```

The local `.venv` used for this phase was bootstrapped with `--system-site-packages` so the already-installed,
version-matched scientific stack could be reused without altering the official repository. Recreating from the
pinned file gives an isolated equivalent.

## Run the official baseline unchanged

```powershell
.\.venv\Scripts\python.exe official\challenges\05-sample-instrument-beam\baseline.py `
  official\challenges\05-sample-instrument-beam\data results\official_baseline_predictions.csv
```

## Reproduce the Phase 1 analysis

```powershell
.\.venv\Scripts\python.exe src\phase1_analysis.py
```
