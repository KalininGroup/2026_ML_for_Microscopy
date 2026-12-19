param([switch]$Sweep, [switch]$Real, [switch]$Lattice, [switch]$Additional, [switch]$Precision, [switch]$Expanded, [switch]$Recall, [switch]$Fresh)
$ErrorActionPreference = 'Stop'
Push-Location $PSScriptRoot
try {
    if (-not $Precision -and -not $Recall) {
        & ./.venv/Scripts/python.exe audit_data.py
        if ($LASTEXITCODE -ne 0) { throw 'Data audit failed' }
    }
    if ($Recall) {
        & ./.venv/Scripts/python.exe prepare_real_masks.py
        if ($LASTEXITCODE -ne 0) { throw 'Mask preparation failed' }
        if ($Fresh) { & ./.venv/Scripts/python.exe recall_features.py --fresh }
        elseif ($Expanded) { & ./.venv/Scripts/python.exe recall_features.py --expanded }
        elseif ($Sweep) { & ./.venv/Scripts/python.exe recall_features.py --sweep }
        else { & ./.venv/Scripts/python.exe recall_features.py }
    } elseif ($Precision) {
        & ./.venv/Scripts/python.exe prepare_real_masks.py
        if ($LASTEXITCODE -ne 0) { throw 'Mask preparation failed' }
        if ($Expanded) { & ./.venv/Scripts/python.exe precision_detector.py --expanded }
        elseif ($Sweep) { & ./.venv/Scripts/python.exe precision_detector.py --sweep }
        else { & ./.venv/Scripts/python.exe precision_detector.py }
    } elseif ($Lattice) {
        & ./.venv/Scripts/python.exe prepare_real_masks.py
        if ($LASTEXITCODE -ne 0) { throw 'Mask preparation failed' }
        if ($Additional) { & ./.venv/Scripts/python.exe lattice_detector.py --additional }
        elseif ($Sweep) { & ./.venv/Scripts/python.exe lattice_detector.py --sweep }
        else { & ./.venv/Scripts/python.exe lattice_detector.py }
    } elseif ($Real) {
        & ./.venv/Scripts/python.exe prepare_real_masks.py
        if ($LASTEXITCODE -ne 0) { throw 'Mask preparation failed' }
        if ($Sweep) { & ./.venv/Scripts/python.exe real_baseline.py --sweep }
        else { & ./.venv/Scripts/python.exe real_baseline.py }
    } else {
        if ($Sweep) { & ./.venv/Scripts/python.exe baseline.py --sweep }
        else { & ./.venv/Scripts/python.exe baseline.py }
    }
    if ($LASTEXITCODE -ne 0) { throw 'Baseline failed' }
    if ($Real -and $Sweep) {
        & ./.venv/Scripts/python.exe summarize_real.py
        if ($LASTEXITCODE -ne 0) { throw 'Summary failed' }
    }
} finally { Pop-Location }
