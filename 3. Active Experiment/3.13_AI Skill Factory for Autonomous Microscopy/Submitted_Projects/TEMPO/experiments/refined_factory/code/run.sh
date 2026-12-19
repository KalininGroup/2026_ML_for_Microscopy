#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
mkdir -p experiments
out=$(mktemp -d "$root/experiments/run-XXXXXX")
echo "$out"
mkdir "$out/skills"
cp "${SKILL_DIR:-skills}"/*.py "$out/skills/"
export MICRA_PORT=${MICRA_PORT:-7536}
link=$((MICRA_PORT+1260))
(cd "$EDMORE/vendor/talos-twin"; exec python -m tem_twin3 --port "$MICRA_PORT" --link-port "$link" --engine python --no-browser --no-workbench) >"$out/server.log" 2>&1 &
pid=$!
trap 'kill "$pid" 2>/dev/null || true; wait "$pid" || true' EXIT
for i in {1..120}; do
  kill -0 "$pid" || { tail "$out/server.log"; exit 1; }
  if grep -q 'Twin ready at' "$out/server.log"; then break; fi
  sleep 1
done
grep -q 'Twin ready at' "$out/server.log" || exit 1
if [[ ${1:-} == factory ]]; then
  shift
  python factory.py "$out" "$@" | tee "$out/bench.log"
else
  if [[ ${TEAM_BENCH:-0} == 1 ]]; then runner=(python team_bench.py); else runner=(python -m mlm3.skills); fi
  "${runner[@]}" "$out/skills" --port "$MICRA_PORT" "$@" | tee "$out/bench.log"
fi
