param([switch]$Recompute)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if ($Recompute -or !(Test-Path results/real_diagnostic_sweep/metrics.csv)) {
        & ./run.ps1 -Real -Sweep
        if ($LASTEXITCODE -ne 0) { throw 'Original real baseline failed' }
    }
    if ($Recompute -or !(Test-Path results/lattice_development/metrics.csv)) {
        & ./run.ps1 -Lattice -Sweep
        if ($LASTEXITCODE -ne 0) { throw 'Development sweep failed' }
    }
    if ($Recompute -or !(Test-Path results/lattice_additional/metrics.csv)) {
        & ./run.ps1 -Lattice -Additional
        if ($LASTEXITCODE -ne 0) { throw 'Additional sweep failed' }
    }
    if ($Recompute -or !(Test-Path project.ipynb)) {
        & ./.venv/Scripts/python.exe build_project_notebook.py
        if ($LASTEXITCODE -ne 0) { throw 'Project notebook failed' }
    }
    & ./.venv/Scripts/python.exe summarize_lattice.py
    if ($LASTEXITCODE -ne 0) { throw 'Lattice summary failed' }
    & ./.venv/Scripts/python.exe verify_lattice.py
    if ($LASTEXITCODE -ne 0) { throw 'Lattice verification failed' }
    if ($Recompute -or !(Test-Path deliverables/manifest.json)) {
        & ./.venv/Scripts/python.exe build_deliverables.py
        if ($LASTEXITCODE -ne 0) { throw 'Deliverable generation failed' }
    }
    & ./.venv/Scripts/python.exe final_checks.py
    if ($LASTEXITCODE -ne 0) { throw 'Final project checks failed' }
} finally { Pop-Location }
