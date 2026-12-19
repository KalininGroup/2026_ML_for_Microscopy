# Offline text-to-speech; writes WAVs only under runs/.
$ErrorActionPreference = 'Stop'
$root = Split-Path -Parent $PSScriptRoot
$lines = Get-Content -LiteralPath (Join-Path $PSScriptRoot 'narration.txt') -Encoding UTF8
$voice = New-Object -ComObject SAPI.SpVoice
$voices = $voice.GetVoices()
$zira = $null
for ($index = 0; $index -lt $voices.Count; $index++) {
    if ($voices.Item($index).GetDescription() -match 'Microsoft Zira') {
        $zira = $voices.Item($index)
        break
    }
}
if ($null -eq $zira) { throw 'The original narration uses the Microsoft Zira desktop voice.' }
$voice.Voice = $zira
$voice.Rate = 0
$i = 0
foreach ($line in $lines) {
    if (-not $line.Trim()) { continue }
    $i++
    $stream = New-Object -ComObject SAPI.SpFileStream
    $stream.Open((Join-Path $root "runs\voice-$i.wav"), 3, $false)
    try {
        $voice.AudioOutputStream = $stream
        $null = $voice.Speak($line, 0)
    } finally {
        $stream.Close()
    }
}
Write-Output "Rendered $i sections using $($voice.Voice.GetDescription())"
