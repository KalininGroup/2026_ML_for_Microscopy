param([switch]$RealSweep, [switch]$Lattice, [switch]$Expanded, [switch]$Recall)
$ErrorActionPreference = 'Stop'
$revision = '8f4a987c78af743098459e5d467f2c1b5f5c11b3'
New-Item -ItemType Directory -Force "$PSScriptRoot/data" | Out-Null
@{ id='gary23ai/EMSeek'; sha=$revision; note='Pinned public dataset identifier; image data are fetched locally.' } | ConvertTo-Json | Set-Content "$PSScriptRoot/dataset-info.json"
Invoke-WebRequest "https://huggingface.co/api/datasets/gary23ai/EMSeek/tree/$revision/atomic_defects/WSe2?recursive=true&limit=1000" -OutFile "$PSScriptRoot/wse2-tree.json"
$imageIds = @('1')
if ($RealSweep) { $imageIds = @('1', '2', '3') }
if ($Lattice) { $imageIds = @('1', '2', '3', '4', '5') }
if ($Expanded) { $imageIds = @(1..25) }
if ($Recall) { $imageIds = @(1..35) }
foreach ($imageId in $imageIds) {
foreach ($kind in @('image', 'label', 'bbox')) {
    $ext = if ($kind -eq 'bbox') { 'txt' } else { 'png' }
    $name = 'atomic_defects__WSe2__' + $kind + '__' + $imageId + '.' + $ext
    Invoke-WebRequest "https://huggingface.co/datasets/gary23ai/EMSeek/resolve/$revision/atomic_defects/WSe2/$kind/$imageId.$ext" -OutFile "$PSScriptRoot/data/$name"
}
}
