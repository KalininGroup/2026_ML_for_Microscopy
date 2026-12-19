$ErrorActionPreference = 'Stop'
Set-Location "$HOME\ChromaGuard-Qatar"
$script = "$HOME\Downloads\ChromaGuard_v04.py"
if (-not (Test-Path -LiteralPath $script)) { throw "Missing $script. Download the original v0.4 script first." }
$original = Join-Path (Get-Location).Path 'ChromaGuard_learned_submission.zip'
$expected = '70AEFCE1A2FC5D12FD69FD8C89EADD79ECD6161018C1679ED3FE6B2EE47A757B'
if ((Get-FileHash -LiteralPath $original -Algorithm SHA256).Hash -ne $expected) { throw 'Original submission hash mismatch.' }
python $script --mode both --seeds 101 211 --candidates baseline robust_global shared_field
if ($LASTEXITCODE -ne 0) { throw 'Benchmark execution failed.' }
$ready = @()
foreach ($candidate in @('robust_global','shared_field')) {
    python $script --package $candidate
    if ($LASTEXITCODE -eq 0) {
        $file = Join-Path (Get-Location).Path "v04_colour_experiments\ChromaGuard_v04_${candidate}_submission.zip"
        if (Test-Path -LiteralPath $file) {
            $ready += $file
            Write-Host "VALIDATED CANDIDATE: $file" -ForegroundColor Green
        }
    } else { Write-Host "Not approved: $candidate" }
}
if ((Get-FileHash -LiteralPath $original -Algorithm SHA256).Hash -ne $expected) { throw 'Original submission changed unexpectedly.' }
if ($ready.Count -eq 0) { Write-Host 'No additional candidate passed. Retain original v0.3.'; exit 0 }
Write-Host 'Only upload validated ZIP files if organizers still permit competition updates.'
explorer.exe /select,"$($ready[0])"
