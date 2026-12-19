#!/bin/bash
# TEMPO - single-command verification (macOS / Linux).
#   ./FINAL_VERIFY.sh              offline: environment, commits, hashes, contract, compile, tests, replay, numbers,
#                                  dashboard data, one-page paper, evaluator loading (if set up)   [no key, no twin]
#   ./FINAL_VERIFY.sh --sim        + development twin smoke test (public profile, skills/, dev seeds 1-3)
#   ./FINAL_VERIFY.sh --compat     + C2 A/B (V5 vs V5.1) on both profiles, find_particles on public main, upstream check
#   ./FINAL_VERIFY.sh --live       authorised model experiment: prints the cost-capped plan; add --yes to spend (<= $1.00)
#   ./FINAL_VERIFY.sh --freeze     record skills/ hashes + choice of profile in results/FROZEN.json (after a decision)
#   ./FINAL_VERIFY.sh --archive    build TEMPO-GITHUB.zip (+ SHA256SUMS) and verify it by clean extraction
# Never runs seeds 1001-1020; never uses validation seeds 201-220 as evidence.
set -u
cd "$(dirname "$0")"
export PYTHONDONTWRITEBYTECODE=1
PY=python3; command -v python3 >/dev/null || { echo "python3 not found"; exit 2; }
SIMPY=""; [[ -x upstream/.venv/bin/python ]] && SIMPY="$PWD/upstream/.venv/bin/python"
[[ -n "${FACTORY_SIM_PYTHON:-}" && -x "${FACTORY_SIM_PYTHON}" ]] && SIMPY="$FACTORY_SIM_PYTHON"
MODE="${1:-}"
echo "TEMPO - FINAL_VERIFY ($(date '+%Y-%m-%d %H:%M'))"
case "$MODE" in
  ""|--offline) exec $PY tools/verify.py ${SIMPY:+--sim-python "$SIMPY"} ;;
  --sim)        exec $PY tools/verify.py ${SIMPY:+--sim-python "$SIMPY"} --sim ;;
  --compat)     exec $PY tools/verify.py ${SIMPY:+--sim-python "$SIMPY"} --compat ;;
  --live)
    [[ -n "$SIMPY" ]] && export FACTORY_SIM_PYTHON="$SIMPY"
    if [[ "${2:-}" == "--yes" ]]; then
      $PY -m factory ablation --pilot --live
    else
      $PY -m factory ablation --pilot
      echo; echo "Also available (each capped, key from .env):"
      echo "  $PY -m factory repair --task center_c2_aperture --incumbent experiments/refined_factory/records/full-01/merged/center_c2_aperture.py --profile public --llm-diagnosis --max-cost 0.25"
      echo "Re-run as ./FINAL_VERIFY.sh --live --yes to execute the pilot."
    fi ;;
  --freeze)     exec $PY tools/freeze.py ;;
  --archive)    exec bash tools/make_archives.sh ;;
  *) sed -n 2,10p "$0"; exit 2 ;;
esac
