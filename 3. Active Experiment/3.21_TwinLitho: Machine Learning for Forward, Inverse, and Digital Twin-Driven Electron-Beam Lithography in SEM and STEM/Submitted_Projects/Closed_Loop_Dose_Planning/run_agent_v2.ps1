# Claude closed-loop agent v2 (with the calibrate_twin tool). Reuses .venv; key comes from anthropic_key.txt (never printed).
# Order: (1) clean test (freshD, layouts 500-503), then re-runs of the earlier processes for comparison.
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'; $env:PYTHONUTF8 = '1'
$log = Join-Path $PSScriptRoot 'results\agent_runs_v2\_run_logs'
New-Item -ItemType Directory -Force -Path $log | Out-Null
$status = Join-Path $log 'STATUS_v2.txt'
function Note($m) { $line = "$(Get-Date -Format s) $m"; Add-Content -Path $status -Value $line; Write-Host $line }
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) { Note 'FAILED: .venv missing, run run_agent_all.cmd first'; exit 1 }
# freshD (clean: process and layouts never looked at) is run three times (r1-r3) to measure run-to-run variation of the Claude agent.
$runs = @(@('freshD','new2','r1'), @('freshB','fresh','r1'), @('hidden','held','r1'), @('freshD','new2','r2'), @('freshD','new2','r3'), @('public','held','r1'), @('freshA','fresh','r1'), @('freshC','new','r1'))
foreach ($r in $runs) {
  Note "START v2 $($r[0]) layouts=$($r[1]) $($r[2])"
  & $py -u agent_eval_v2.py --process $r[0] --layouts $r[1] --run $r[2] --model claude-sonnet-5-5 *>&1 | Tee-Object -FilePath (Join-Path $log "v2_$($r[0])_$($r[1])_$($r[2]).log") | Out-Host
  Note "END v2 $($r[0]) exit=$LASTEXITCODE"
}
Note 'ALL DONE'
