# Make predictions.csv for the blind test with the merged TipSentinel detector.
#   powershell -ExecutionPolicy Bypass -File run_blind.ps1 -Package <extracted blind-test package folder> [-Out predictions.csv]
# Needs the package's pinned runtime (run setup_env.cmd in the package once). About 10-20 s per scan.
param([Parameter(Mandatory=$true)][string]$Package, [string]$Out = "")
$ErrorActionPreference = 'Stop'
$Package = (Resolve-Path -LiteralPath $Package).Path
$Tau = '0.5'   # official score.py calibrate, pooled 40 clean train+val scans, FAR 0.05
$python = Join-Path $Package '.afm-runtime/afm-challenge-310/python.exe'
if (!(Test-Path $python)) { throw "Run setup_env.cmd in the blind-test package first (runtime not found at $python)" }
if ($Out -eq '') { $Out = Join-Path $PSScriptRoot 'predictions.csv' }
$old = $env:PYTHONPATH; $oldT = $env:OPENBLAS_NUM_THREADS
try {
  $env:PYTHONPATH = $PSScriptRoot; $env:OPENBLAS_NUM_THREADS = '1'
  & $python -B (Join-Path $Package 'code/evaluation/blind_submit.py') `
    --detector tipsentinel.detector:TipSentinelDetector `
    --manifest (Join-Path $Package 'data/blind_test/manifest.json') `
    --scans (Join-Path $Package 'data/blind_test') --out $Out --tau $Tau
  if ($LASTEXITCODE -ne 0) { throw 'blind_submit failed' }
  Write-Host "wrote $Out"
} finally { $env:PYTHONPATH = $old; $env:OPENBLAS_NUM_THREADS = $oldT }
