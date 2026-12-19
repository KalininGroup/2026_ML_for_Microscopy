# Runs the Claude closed-loop agent end to end on Windows. Logs go to results\agent_runs\_run_logs\.
# The API key is read by agent_loop.py from anthropic_key.txt (fallback: ANTHROPIC_API_KEY). It is never printed here.
$ErrorActionPreference = 'Continue'
Set-Location -LiteralPath $PSScriptRoot
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONUTF8 = '1'
$log = Join-Path $PSScriptRoot 'results\agent_runs\_run_logs'
New-Item -ItemType Directory -Force -Path $log | Out-Null
$status = Join-Path $log 'STATUS.txt'
function Note($m) { $line = "$(Get-Date -Format s) $m"; Add-Content -Path $status -Value $line; Write-Host $line }

Note 'script started'
$py = Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
if (-not (Test-Path $py)) {
    Note 'creating .venv'
    if (Get-Command py -ErrorAction SilentlyContinue) { & py -3 -m venv .venv } else { & python -m venv .venv }
}
if (-not (Test-Path $py)) { Note 'FAILED: could not create .venv (is Python installed?)'; exit 1 }

Note 'pip: numpy scipy matplotlib anthropic'
& $py -m pip install --upgrade pip *>&1 | Out-File -FilePath (Join-Path $log 'pip_base.log') -Encoding utf8
& $py -m pip install numpy scipy matplotlib anthropic *>&1 | Out-File -FilePath (Join-Path $log 'pip_base.log') -Encoding utf8 -Append
if ($LASTEXITCODE -ne 0) { Note 'FAILED: pip install of base packages, see pip_base.log'; exit 1 }

Note 'pip: torch (CPU)'
& $py -m pip install torch --index-url https://download.pytorch.org/whl/cpu *>&1 | Out-File -FilePath (Join-Path $log 'pip_torch.log') -Encoding utf8
if ($LASTEXITCODE -ne 0) { Note 'FAILED: pip install torch, see pip_torch.log'; exit 1 }

& $py -c "import torch, numpy, scipy, matplotlib, anthropic; print('imports ok, torch', torch.__version__)" *>&1 | Tee-Object -FilePath (Join-Path $log 'imports.log')
if ($LASTEXITCODE -ne 0) { Note 'FAILED: import check, see imports.log'; exit 1 }

function Run($name, [string[]]$pyArgs) {
    Note "START $name"
    & $py -u @pyArgs *>&1 | Tee-Object -FilePath (Join-Path $log "$name.log") | Out-Host
    $code = $LASTEXITCODE
    Note "END $name exit=$code"
    return [int]$code
}

$rc = Run 'step3_agent_loop_dots101_public' @('agent_loop.py', '--layout', 'dots:101', '--process', 'public', '--model', 'claude-sonnet-5-5')
if ($rc -ne 0) { Note 'agent_loop.py failed; not starting the evals'; exit 1 }

Run 'step4a_eval_freshA' @('agent_eval.py', '--process', 'freshA', '--fresh-layouts', '--model', 'claude-sonnet-5-5') | Out-Null
Run 'step4b_eval_freshB' @('agent_eval.py', '--process', 'freshB', '--fresh-layouts', '--model', 'claude-sonnet-5-5') | Out-Null
Run 'step4c_eval_public' @('agent_eval.py', '--process', 'public', '--model', 'claude-sonnet-5-5') | Out-Null
Note 'ALL DONE'
