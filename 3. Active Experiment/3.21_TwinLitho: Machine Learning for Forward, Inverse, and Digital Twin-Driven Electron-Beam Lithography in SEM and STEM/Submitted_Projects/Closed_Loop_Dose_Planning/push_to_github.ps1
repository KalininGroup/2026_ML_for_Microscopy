# Publishes this folder to a NEW, EMPTY, PUBLIC GitHub repository.
# Usage (PowerShell, from this folder):
#   powershell -ExecutionPolicy Bypass -File .\push_to_github.ps1 -RepoUrl https://github.com/<you>/<repo>.git
param([Parameter(Mandatory = $true)][string]$RepoUrl)
$ErrorActionPreference = 'Stop'

if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
    Write-Host "Git is not installed. Install it from https://git-scm.com/download/win, reopen PowerShell, run this again." -ForegroundColor Red
    exit 1
}
if (-not (Test-Path .git)) { git init -b main | Out-Null }

# make sure identity exists for the commit (local to this repo only)
if (-not (git config user.name))  { git config user.name  "Mehedi Hassan Dipu" }
if (-not (git config user.email)) { git config user.email "mehedihassandipu@users.noreply.github.com" }

git add -A

# safety checks: never publish the key, env files or virtual environments
$staged = git diff --cached --name-only
$bad = $staged | Where-Object { $_ -match 'anthropic_key|(^|/)\.env$|(^|/)\.venv' }
$leak = git grep --cached -l "sk-ant-" -- . ":!make_submission_zip.py" ":!push_to_github.ps1" 2>$null
if ($bad -or $leak) {
    git reset | Out-Null
    Write-Host "STOP: a secret or environment file would be published:" -ForegroundColor Red
    $bad; $leak
    exit 1
}
Write-Host ("Files to publish: " + ($staged | Measure-Object).Count)

git commit -m "TwinLitho 3.21 hackathon submission" | Out-Null
if (git remote) { git remote set-url origin $RepoUrl } else { git remote add origin $RepoUrl }
git branch -M main
git push -u origin main
Write-Host "Done. Open the repo in a private window and confirm you can see it without logging in." -ForegroundColor Green
