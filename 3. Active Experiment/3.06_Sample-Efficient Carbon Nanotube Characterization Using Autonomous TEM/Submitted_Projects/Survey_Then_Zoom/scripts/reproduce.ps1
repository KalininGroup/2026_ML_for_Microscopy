# Reproduce the eval results on Windows.
#   .\scripts\reproduce.ps1          full run: 25 eval samples x budgets 0..300 s (long; uses 4 processes)
#   .\scripts\reproduce.ps1 -Quick   check the setup: 2 samples, budgets 0 and 15 s (a few minutes)
param([switch]$Quick)
$ErrorActionPreference = "Stop"
$repo = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$third = Join-Path $repo "third_party"
$data = Join-Path $third "tem_cnt_data"
if (-not (Test-Path $data)) { git clone https://github.com/cab-ucf/tem_cnt_data.git $data }
git -C $data checkout -q 712f1dd
if (-not (Test-Path (Join-Path $repo ".venv"))) { py -3 -m venv (Join-Path $repo ".venv") }
$python = Join-Path $repo ".venv\Scripts\python.exe"
& $python -m pip install -q --upgrade pip
& $python -m pip install -q -r (Join-Path $repo "requirements.txt")
# Prebuilt simulator wheel (built by us from cab-ucf/tem_sim @ 34e57ab, GPL-3.0), so no Rust toolchain is needed.
& $python -m pip install -q (Join-Path $repo "wheels\temtwin-0.1.0-cp39-abi3-win_amd64.whl")
$env:TEM_CNT_DATA_DIR = $data
& $python (Join-Path $repo "agent\smoke_test.py")
if ($Quick) {
  & $python (Join-Path $repo "agent\evaluate.py") --agent (Join-Path $repo "agent\agent.py") --folder eval --samples S9,S12 --budgets 0,15 --jobs 2 --out (Join-Path $repo "results\quick")
} else {
  & $python (Join-Path $repo "agent\evaluate.py") --agent (Join-Path $repo "agent\agent.py") --folder eval --out (Join-Path $repo "results\eval")
}
