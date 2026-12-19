#!/bin/sh
# Score the agent against running simulators: agent/bench.sh <output folder> [bench options]
D="$(cd "$(dirname "$0")/.." && pwd)"; OUT="$1"; shift
cd "$D/MLM3_Challenges" && PYTHONWARNINGS=ignore EDMORE="$D/EDMORE" "$D/.venv/bin/python" -u -m mlm3.gui_agent "$D/agent/agent.py" --no-start --out "$D/runs/$OUT" "$@"
