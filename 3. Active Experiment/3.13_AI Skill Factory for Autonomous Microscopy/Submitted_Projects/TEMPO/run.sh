#!/bin/bash
# Single-command demonstration.
#   ./run.sh              offline: doctor + integrity checks + failure->repair demo + export (no key, no simulator, ~15 s)
#   ./run.sh live TASK    one LIVE generate/repair loop for TASK on the public profile (needs ./setup.sh and .env; capped at $0.50)
set -eu
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
[[ -x upstream/.venv/bin/python ]] && export FACTORY_SIM_PYTHON="$PWD/upstream/.venv/bin/python"
if [[ "${1:-demo}" == "live" ]]; then
  exec python3 -m factory generate --task "${2:?usage: ./run.sh live <task>}" --profile public --max-iterations 4 --max-cost 0.5 --llm-diagnosis
fi
python3 -m factory doctor || true
python3 -m factory verify | tail -3
python3 -m factory demo
python3 -m factory export --out export/skills
echo
echo "Standalone skills exported to export/skills (MANIFEST.json lists sha256 + provenance)."
echo "Dashboard: dashboard/TEMPO-Dashboard.html   Summary: paper/TEMPO-Summary.pdf   Full check: ./FINAL_VERIFY.sh"
