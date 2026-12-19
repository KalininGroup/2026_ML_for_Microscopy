# Claude closed-loop batch on the hidden shift (12 held-out layouts). Reuses .venv; key comes from anthropic_key.txt (never printed).
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'
$log = Join-Path $PSScriptRoot 'results\agent_runs\_run_logs'
New-Item -ItemType Directory -Force -Path $log | Out-Null
$status = Join-Path $log 'STATUS_hidden.txt'
function Note($m) { $line = "$(Get-Date -Format s) $m"; Add-Content -Path $status -Value $line; Write-Host $line }
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { Note 'FAILED: .venv missing, run run_agent_all.cmd first'; exit 1 }
Note 'START eval_hidden'
& $py -u agent_eval.py --process hidden --model claude-sonnet-5-5 *>&1 | Tee-Object -FilePath (Join-Path $log 'step5_eval_hidden.log') | Out-Host
Note "END eval_hidden exit=$LASTEXITCODE"
Note 'ALL DONE'
