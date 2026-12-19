#!/bin/sh
# Start the three simulated microscopes and keep them running (stop with Ctrl-C).
D="$(cd "$(dirname "$0")/.." && pwd)"; PY="$D/.venv/bin/python"; export TEM_TWIN_WAVE_CACHE=1
trap 'kill 0' INT TERM
cd "$D/EDMORE/vendor/talos-twin"
PYTHONPATH="$D/EDMORE/vendor/emtwin:$D/EDMORE/vendor/talos-twin" "$PY" -m tem_twin3 --no-browser --port 7524 --link-port 8777 --workbench-port 8780 &
PYTHONPATH="$D/EDMORE/vendor/emtwin:$D/EDMORE/vendor/talos-twin" "$PY" -m tem_twin3 --no-browser --port 7525 --link-port 8778 --workbench-port 8781 --instrument talos_f200x &
cd "$D/EDMORE/vendor/sem-twin"; PYTHONPATH="$D/EDMORE/vendor/emtwin:$D/EDMORE/vendor/sem-twin" "$PY" -m sem_twin --no-browser &
wait
