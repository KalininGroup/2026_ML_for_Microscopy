# Runs render118.py thermal as one process per scene and seed block, at most $Max at a time (each commits about 2.9 GB).
# Usage: launch118.ps1 <outdir> <amplitudes.json> <configs> <max> <scene> [scene ...]
param([string]$Out,[string]$Amp,[int]$K,[int]$Max,[Parameter(ValueFromRemainingArguments=$true)][string[]]$Scenes)
$rt = Join-Path $env:APPDATA 'Microscopy Hackathon 3\runtime\cc9c11310ff8357c118ef65a1af0e7f6\venv\Scripts\python.exe'
$d = Split-Path -Parent $MyInvocation.MyCommand.Path
New-Item -ItemType Directory -Force "$d\$Out\logs" | Out-Null
$tic = Get-Date; $running = @(); $jobs = @()
foreach ($s in $Scenes) { foreach ($seed in 118001,118002,118003,118004) {
  if (Test-Path "$d\$Out\$s-$seed-$K.npz") { continue }
  while (@($running | Where-Object { -not $_.HasExited }).Count -ge $Max) { Start-Sleep -Seconds 5 }
  $env:SEEDS118 = "$seed"
  $p = Start-Process -FilePath $rt -ArgumentList '-I','-B',"`"$d\render118.py`"",'thermal',"`"$d\$Out`"","`"$d\$Amp`"",$K,$s -NoNewWindow -PassThru -RedirectStandardOutput "$d\$Out\logs\$s-$seed-$K.log" -RedirectStandardError "$d\$Out\logs\$s-$seed-$K.err"
  $null = $p.Handle; $running += $p; $jobs += [pscustomobject]@{P=$p;Name="$s-$seed-$K"}
} }
if ($running) { $running | Wait-Process }
$bad = 0
foreach ($s in $Scenes) { foreach ($seed in 118001,118002,118003,118004) { if (-not (Test-Path "$d\$Out\$s-$seed-$K.npz")) { "MISSING $s-$seed-$K"; $bad++ } } }
foreach ($j in $jobs) { if ($j.P.ExitCode -ne 0) { "EXIT $($j.P.ExitCode) $($j.Name)" } }
"{0} started, {1} missing, {2:n1} min" -f $jobs.Count, $bad, ((Get-Date)-$tic).TotalMinutes
if ($bad) { exit 1 }
