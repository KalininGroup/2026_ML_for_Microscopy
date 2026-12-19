# One-time setup: download the organizers' package (1.68 GB), verify it, unzip it,
# and build their pinned Python 3.12 environment.
# Run from the repo root in PowerShell:   .\scripts\setup_data.ps1
$ErrorActionPreference = 'Stop'
$repo = Split-Path -Parent $PSScriptRoot
$data = Join-Path $repo 'data'
$zip = Join-Path $data 'challenge_3_10.zip'
$dest = Join-Path $data 'challenge_3_10'
$url = 'https://auburn.box.com/shared/static/zx0ykai4grtyyp7w9atx21nwoxdhcuyn.zip'
$sha = '962f873abf9696b8af63c8aa5ceef7ff21cec3f2430fc8281c564f350a977fd8'

New-Item -ItemType Directory -Force $data | Out-Null
if (-not (Test-Path $zip)) {
    Write-Host 'Downloading 1.68 GB ...'
    curl.exe -L --retry 5 -o $zip $url
}
if ((Get-FileHash -LiteralPath $zip -Algorithm SHA256).Hash -ne $sha) {
    throw 'SHA-256 of the zip does not match the organizers README. Delete data\challenge_3_10.zip and run again.'
}
if (-not (Test-Path (Join-Path $dest 'README.md'))) {
    Write-Host 'Unzipping ...'
    Expand-Archive -LiteralPath $zip -DestinationPath $dest
}
if (-not (Test-Path (Join-Path $dest '.afm-runtime\ready'))) {
    Write-Host 'Building the organizers Python environment (a few minutes) ...'
    cmd /c "`"$(Join-Path $dest 'setup_env.cmd')`""
    if ($LASTEXITCODE -ne 0) { throw 'setup_env.cmd failed' }
}
Write-Host 'Installing extras (PyTorch) ...'
& (Join-Path $repo 'py.cmd') -m pip install -r (Join-Path $repo 'requirements-extra.txt')
if ($LASTEXITCODE -ne 0) { Write-Host 'PyTorch GPU build failed to install; try:  .\py.cmd -m pip install torch' }
Write-Host 'Done. Test with:  .\py.cmd -m unittest discover -s tests'

