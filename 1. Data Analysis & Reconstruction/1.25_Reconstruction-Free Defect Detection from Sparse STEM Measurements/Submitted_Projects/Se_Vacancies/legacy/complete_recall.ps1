param([switch]$Recompute)
$ErrorActionPreference='Stop'
Push-Location $PSScriptRoot
try {
    & ./run.ps1 -Recall
    if ($LASTEXITCODE -ne 0) { throw 'Recall entry-point smoke failed' }
    & ./.venv/Scripts/python.exe recall_features.py --input-control
    if ($LASTEXITCODE -ne 0) { throw 'Input control failed' }
    if ($Recompute -or -not (Test-Path results/recall_development/run.json)) {
        & ./run.ps1 -Recall -Sweep
        if ($LASTEXITCODE -ne 0) { throw 'Development features failed' }
    }
    if ($Recompute -or -not (Test-Path recall_calibration.json)) {
        & ./.venv/Scripts/python.exe calibrate_recall.py
        if ($LASTEXITCODE -ne 0) { throw 'Development calibration failed' }
    }
    if ($Recompute -or -not (Test-Path results/recall_expanded/run.json)) {
        & ./run.ps1 -Recall -Expanded
        if ($LASTEXITCODE -ne 0) { throw 'Previous diagnostics failed' }
    }
    if ($Recompute -or -not (Test-Path results/recall_fresh/run.json)) {
        & ./run.ps1 -Recall -Fresh
        if ($LASTEXITCODE -ne 0) { throw 'Fresh diagnostics failed' }
    }
    foreach ($script in @('evaluate_recall.py','verify_recall.py','build_recall_report.py','build_recall_notebook.py')) {
        & ./.venv/Scripts/python.exe $script
        if ($LASTEXITCODE -ne 0) { throw "$script failed" }
    }
} finally { Pop-Location }
