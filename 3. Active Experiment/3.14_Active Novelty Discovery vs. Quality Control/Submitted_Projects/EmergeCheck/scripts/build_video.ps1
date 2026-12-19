param(
    [string] $PythonExe = 'python',
    [string] $ResultsDirectory = 'results/full-revision'
)

$ErrorActionPreference = 'Stop'
$root = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$temporary = Join-Path ([System.IO.Path]::GetTempPath()) ('micnovelty-pitch-' + [Guid]::NewGuid().ToString('N'))
$output = Join-Path $root 'submission'
$ffmpeg = (Get-Command ffmpeg -ErrorAction Stop).Source
$ffprobe = (Get-Command ffprobe -ErrorAction Stop).Source
$null = New-Item -ItemType Directory -Path $temporary
$files = [System.Collections.Generic.List[string]]::new()
$culture = [System.Globalization.CultureInfo]::InvariantCulture

function ClockText([double] $Seconds) {
    return [TimeSpan]::FromSeconds($Seconds).ToString('hh\:mm\:ss\,fff')
}

Push-Location $root
try {
    & $PythonExe -m scripts.build_submission --results $ResultsDirectory --frames $temporary
    if ($LASTEXITCODE -ne 0) { throw 'Could not create the report and video slides.' }
    $narrationPath = Join-Path $temporary 'narration.json'
    $files.Add($narrationPath)
    $narration = Get-Content -LiteralPath $narrationPath -Raw -Encoding UTF8 | ConvertFrom-Json
    Add-Type -AssemblyName System.Speech
    $voice = [System.Speech.Synthesis.SpeechSynthesizer]::new()
    $voice.SelectVoice('Microsoft Zira Desktop')
    $voice.Rate = -1
    $segments = [System.Collections.Generic.List[string]]::new()
    $captions = [System.Collections.Generic.List[string]]::new()
    $elapsed = 0.0
    $caption = 1
    try {
        for ($i = 1; $i -le $narration.Count; $i++) {
            $audio = Join-Path $temporary "slide-$i.wav"
            $image = Join-Path $temporary "slide-$i.png"
            $clip = Join-Path $temporary "clip-$i.mp4"
            $files.AddRange([string[]]@($audio, $image, $clip))
            $voice.SetOutputToWaveFile($audio)
            $voice.Speak([string]$narration[$i - 1])
            $voice.SetOutputToNull()
            $audioTime = & $ffprobe -v error -show_entries format=duration -of 'default=noprint_wrappers=1:nokey=1' $audio
            if ($LASTEXITCODE -ne 0) { throw "Could not measure slide $i narration." }
            $seconds = [double]::Parse($audioTime, $culture)
            $clipTime = [Math]::Ceiling(($seconds + 0.7) * 25) / 25
            & $ffmpeg -v error -y -loop 1 -i $image -i $audio -af apad -t ($clipTime.ToString('0.00', $culture)) -vf format=yuv420p -c:v libx264 -preset fast -crf 20 -r 25 -c:a aac -ar 48000 -ac 1 $clip
            if ($LASTEXITCODE -ne 0) { throw "Could not encode slide $i." }
            $segments.Add("file 'clip-$i.mp4'")
            $words = [string[]]($narration[$i - 1] -split '\s+')
            for ($j = 0; $j -lt $words.Count; $j += 12) {
                $last = [Math]::Min($j + 11, $words.Count - 1)
                $start = $elapsed + $seconds * $j / $words.Count
                $end = $elapsed + $seconds * ($last + 1) / $words.Count
                $captions.Add([string]$caption)
                $captions.Add("$(ClockText $start) --> $(ClockText $end)")
                $captions.Add($words[$j..$last] -join ' ')
                $captions.Add('')
                $caption++
            }
            $elapsed += $clipTime
        }
    } finally {
        $voice.Dispose()
    }
    $list = Join-Path $temporary 'segments.txt'
    $files.Add($list)
    [IO.File]::WriteAllLines($list, $segments, [Text.UTF8Encoding]::new($false))
    $srt = Join-Path $output 'captions_en.srt'
    [IO.File]::WriteAllLines($srt, $captions, [Text.UTF8Encoding]::new($false))
    $video = Join-Path $output 'presentation.mp4'
    & $ffmpeg -v error -y -f concat -safe 1 -i $list -i $srt -map '0:v' -map '0:a' -map '1:0' -c:v copy -c:a copy -c:s mov_text -metadata:s:s:0 language=eng -movflags '+faststart' $video
    if ($LASTEXITCODE -ne 0) { throw 'Could not assemble the presentation.' }
    & $ffprobe -v error -show_entries 'format=duration:stream=codec_type,width,height' -of json $video
    if ($LASTEXITCODE -ne 0) { throw 'Could not verify the presentation streams.' }
} finally {
    Pop-Location
    foreach ($file in $files) {
        if (Test-Path -LiteralPath $file -PathType Leaf) {
            Remove-Item -LiteralPath $file
        }
    }
    if (-not (Get-ChildItem -LiteralPath $temporary -Force)) {
        Remove-Item -LiteralPath $temporary
    }
}
