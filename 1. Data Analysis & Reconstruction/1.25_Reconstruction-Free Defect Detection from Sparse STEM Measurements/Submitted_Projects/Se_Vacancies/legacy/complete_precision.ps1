param([switch]$Recompute)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if ($Recompute -or !(Test-Path results/precision_development/inference.csv)) {
        & ./run.ps1 -Precision -Sweep
        if ($LASTEXITCODE -ne 0) { throw 'Precision development inference failed' }
    }
    if ($Recompute -or !(Test-Path precision_calibration.json)) {
        & ./.venv/Scripts/python.exe calibrate_precision.py
        if ($LASTEXITCODE -ne 0) { throw 'Development-only calibration failed' }
    }
    if ($Recompute -or !(Test-Path results/precision_expanded/run.json)) {
        & ./run.ps1 -Precision -Expanded
        if ($LASTEXITCODE -ne 0) { throw 'Expanded inference failed' }
    }
    if ($Recompute -or !(Test-Path precision_project.ipynb) -or !(Test-Path precision-completion.json)) {
        & ./.venv/Scripts/python.exe build_precision_notebook.py
        if ($LASTEXITCODE -ne 0) { throw 'Precision notebook failed' }
    }
    & ./.venv/Scripts/python.exe score_precision.py
    if ($LASTEXITCODE -ne 0) { throw 'Development scoring failed' }
    & ./.venv/Scripts/python.exe score_precision.py --expanded
    if ($LASTEXITCODE -ne 0) { throw 'Expanded scoring failed' }
    & ./.venv/Scripts/python.exe summarize_precision.py
    if ($LASTEXITCODE -ne 0) { throw 'Expanded summary failed' }
    & ./.venv/Scripts/python.exe verify_precision.py
    if ($LASTEXITCODE -ne 0) { throw 'Expanded verification failed' }
    & ./.venv/Scripts/python.exe plot_precision_cases.py
    if ($LASTEXITCODE -ne 0) { throw 'Qualitative figures failed' }
    & ./.venv/Scripts/python.exe build_precision_report.py
    if ($LASTEXITCODE -ne 0) { throw 'Times New Roman 12 pt report failed' }
    & ./.venv/Scripts/python.exe final_precision_checks.py
    if ($LASTEXITCODE -ne 0) { throw 'Final expanded-study checks failed' }
} finally { Pop-Location }
