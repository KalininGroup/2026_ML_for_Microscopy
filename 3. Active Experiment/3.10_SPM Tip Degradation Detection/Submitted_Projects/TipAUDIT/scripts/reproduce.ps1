# One command that reproduces every reported number and figure.
#
#   .\scripts\reproduce.ps1            # uses the committed network weights (about 25 min)
#   .\scripts\reproduce.ps1 -Retrain   # also regenerates the simulated data and retrains (about 2.5 h, GPU)
#
# Run from the repo root after .\scripts\setup_data.ps1. All seeds are fixed in the scripts.
param([switch]$Retrain)
$ErrorActionPreference = "Stop"
Set-Location (Split-Path -Parent $PSScriptRoot)

function Invoke-Step($what) {
    Write-Host "`n=== $what ===" -ForegroundColor Cyan
    & .\py.cmd @args
    if ($LASTEXITCODE -ne 0) { throw "step failed: $what" }
}

if ($Retrain) {
    Invoke-Step "simulated strips, analytic scenes" scripts\make_sim_data.py --n 3000 --name train
    Invoke-Step "simulated hold-out, analytic scenes" scripts\make_sim_data.py --n 400 --name holdout --seed 777
    Invoke-Step "simulated strips, extra scenes" scripts\make_sim_data.py --n 1500 --name trainx --seed 31 --scenes extra
    Invoke-Step "simulated hold-out, extra scenes" scripts\make_sim_data.py --n 200 --name holdoutx --seed 778 --scenes extra
    Invoke-Step "train network v2" scripts\train_cnn.py --name cnn_v2 --train train,trainx --holdout holdout,holdoutx --epochs 30
    Invoke-Step "train damage-type classifier" scripts\train_event_classifier.py --name event_v1
}
Invoke-Step "tests (no peeking at future lines)" -m unittest discover -s tests
Invoke-Step "thresholds from the training scans" scripts\calibrate_combined.py cnn_v2
Invoke-Step "streamed evaluation of every detector" evaluate.py
Invoke-Step "trade-off table and figure" scripts\phase3_tradeoff.py
Invoke-Step "alarm examples figure" scripts\phase3_explain.py
Invoke-Step "damage-type confusion matrices" scripts\phase4_classification.py
Invoke-Step "blind tip reconstruction figure" scripts\phase4_tip_reconstruction.py
Invoke-Step "reconstruction scored on simulated scans" scripts\phase4_reconstruction_eval.py
Invoke-Step "headline results figure" scripts\phase5_summary_figure.py
Invoke-Step "demo animation, abrupt fracture" scripts\make_demo_gif.py scan_val_042
Invoke-Step "demo animation, gradual blunting" scripts\make_demo_gif.py scan_val_034
Write-Host "`nDone. Numbers: results\metrics.md, results\phase3_tradeoff.md, results\phase4_*.md, results\phase5_summary.md" -ForegroundColor Green
