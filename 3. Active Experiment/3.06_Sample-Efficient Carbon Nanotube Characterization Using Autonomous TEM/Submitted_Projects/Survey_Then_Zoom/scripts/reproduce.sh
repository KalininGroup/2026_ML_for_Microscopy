#!/usr/bin/env bash
# Reproduce the eval results on Linux/macOS. Builds the simulator from source: needs a Rust toolchain
# (https://rustup.rs) because only a Windows wheel is shipped in wheels/.
#   bash scripts/reproduce.sh          full run: 25 eval samples x budgets 0..300 s
#   bash scripts/reproduce.sh --quick  check the setup: 2 samples, budgets 0 and 15 s
set -euo pipefail
repo="$(cd "$(dirname "$0")/.." && pwd)"
third="$repo/third_party"; sim="$third/tem_sim"; data="$third/tem_cnt_data"
[ -d "$sim/.git" ] || git clone https://github.com/cab-ucf/tem_sim.git "$sim"
git -C "$sim" checkout -q 34e57ab
[ -d "$data/.git" ] || git clone https://github.com/cab-ucf/tem_cnt_data.git "$data"
git -C "$data" checkout -q 712f1dd
[ -d "$repo/.venv" ] || python3 -m venv "$repo/.venv"
python="$repo/.venv/bin/python"
"$python" -m pip install -q --upgrade pip
"$python" -m pip install -q -r "$repo/requirements.txt"
"$python" -m pip install -q "$sim/py"
export TEM_CNT_DATA_DIR="$data"
"$python" "$repo/agent/smoke_test.py"
if [ "${1:-}" = "--quick" ]; then
  "$python" "$repo/agent/evaluate.py" --agent "$repo/agent/agent.py" --folder eval --samples S9,S12 --budgets 0,15 --jobs 2 --out "$repo/results/quick"
else
  "$python" "$repo/agent/evaluate.py" --agent "$repo/agent/agent.py" --folder eval --out "$repo/results/eval"
fi
