# Lay the scene video, and optionally the webcam video and the voice track, over the rendered animation.
#
#   .\join.ps1 -Anim F:\MicroHack_video\anim.mp4 -Scene <run>\video_scan35.mp4 -Out F:\MicroHack_video\final.mp4
#              [-Webcam webcam.mp4] [-Audio voice.wav] [-RecStart 0] [-Loudnorm] [-HideBox] [-SceneStart 61] [-SceneLength 35]
#              [-FadeIn 0.3] [-FadeOut 0.5] [-Ffmpeg ffmpeg]
#
# The scene is scaled to 1690 x 950 and put at the top left from SceneStart for SceneLength seconds; the webcam is scaled
# to 212 x 119 and put at 1702,956 for the whole video. The scene fades in and out (FadeIn, FadeOut seconds; anim.js expects
# 0.3 and 0.5). Only scale, format, fade, setpts and overlay are used (works with ffmpeg 4.0).
# RecStart: the second of the webcam and voice files at which the video's second 0 lies (both may be the same recording).
# HideBox: paint the empty webcam box white (for a version without webcam picture).
# Loudnorm: level the voice to -16 LUFS (ffmpeg loudnorm, one pass); nothing else is done to the sound.
param(
    [Parameter(Mandatory = $true)][string]$Anim,
    [Parameter(Mandatory = $true)][string]$Scene,
    [Parameter(Mandatory = $true)][string]$Out,
    [string]$Webcam = "",
    [string]$Audio = "",
    [double]$RecStart = 0.0,
    [switch]$Loudnorm,
    [switch]$HideBox,
    [double]$SceneStart = 61.0,
    [double]$SceneLength = 35.0,
    [double]$FadeIn = 0.3,
    [double]$FadeOut = 0.5,
    [string]$Ffmpeg = "ffmpeg"
)
$ErrorActionPreference = "Stop"
foreach ($f in @($Anim, $Scene, $Webcam, $Audio)) {
    if ($f -ne "" -and -not (Test-Path -LiteralPath $f)) { Write-Error "file not found: $f"; exit 1 }
}
$inv = [System.Globalization.CultureInfo]::InvariantCulture
$t0 = $SceneStart.ToString($inv)
$t1 = ($SceneStart + $SceneLength).ToString($inv)

$inputs = @("-i", $Anim, "-i", $Scene)
# the scene fades in and out through its alpha, so that the slide before and the stage after show through at its borders
$fo = ($SceneLength - $FadeOut).ToString($inv)
$fades = "format=yuva420p,fade=t=in:st=0:d=$($FadeIn.ToString($inv)):alpha=1,fade=t=out:st=$($fo):d=$($FadeOut.ToString($inv)):alpha=1"
$filter = "[1:v]scale=1690:950,$fades,setpts=PTS-STARTPTS+$t0/TB[sc];[0:v][sc]overlay=0:0:eof_action=pass:enable='gte(t,$t0)*lt(t,$t1)'[v1]"
$video = "[v1]"
$next = 2
if ($Webcam -ne "") {
    $inputs += @("-ss", $RecStart.ToString($inv), "-i", $Webcam)
    $filter += ";[$($next):v]scale=212:119,setpts=PTS-STARTPTS[wc];[v1][wc]overlay=1702:956:eof_action=pass[v2]"
    $video = "[v2]"
    $next += 1
}
if ($HideBox) {
    $filter += ";$($video)drawbox=x=1696:y=950:w=224:h=130:color=white:t=fill[vb]"
    $video = "[vb]"
}
$maps = @("-map", $video)
$codec = @("-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18")
if ($Audio -ne "") {
    $inputs += @("-ss", $RecStart.ToString($inv), "-i", $Audio)
    if ($Loudnorm) {
        $filter += ";[$($next):a]loudnorm=I=-16:TP=-1.5:LRA=11,aresample=48000[au]"
        $maps += @("-map", "[au]")
    } else {
        $maps += @("-map", "$($next):a")
    }
    $codec += @("-c:a", "aac", "-b:a", "192k", "-shortest")
}
$all = @("-y", "-loglevel", "error") + $inputs + @("-filter_complex", $filter) + $maps + $codec + @($Out)
& $Ffmpeg @all
if ($LASTEXITCODE -ne 0) { Write-Error "ffmpeg ended with code $LASTEXITCODE"; exit 1 }
if (-not (Test-Path -LiteralPath $Out)) { Write-Error "no output written"; exit 1 }
"written: $Out ($([math]::Round((Get-Item -LiteralPath $Out).Length / 1MB, 1)) MB); the video is as long as the animation"
