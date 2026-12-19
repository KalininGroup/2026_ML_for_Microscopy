#!/usr/bin/env bash
# Runs several tests in a row: agente/lote.sh <folder> "gui seed level" ["gui seed level" ...]
# On a laptop without its charger it waits, so that the tests do not empty the battery.
cd "$(dirname "$0")" && out=runs/$1 && mkdir -p "$out" && shift
charged() {
  command -v powershell > /dev/null || return 0
  powershell -NoProfile -Command 'foreach ($b in Get-CimInstance Win32_Battery) { if ($b.BatteryStatus -eq 1 -and $b.EstimatedChargeRemaining -lt 60) { exit 1 } }'
}
for t in "$@"; do
  set -- $t
  n=$1_$2_L$3
  until charged; do echo "on battery: waiting before $n"; sleep 120; done
  GUI_AGENT_TRACE=$out/trace_$n bash run.sh my_agent.py --guis "$1" --seed "$2" --level "$3" --out "$out/$n" > "$out/$n.log" 2>&1
  echo "$n: $(tail -n 3 "$out/$n.log" | tr '\n' ' ')"
done
