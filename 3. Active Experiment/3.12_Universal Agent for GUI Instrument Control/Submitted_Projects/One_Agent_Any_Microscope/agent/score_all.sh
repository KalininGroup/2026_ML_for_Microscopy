#!/bin/sh
# The two scores we report: agent/score_all.sh <name> <seed>. Run it again after an interruption: finished parts are kept.
# float = floating panels, fresh = docked panels; both on layouts of a seed that was never used while building the agent
D="$(cd "$(dirname "$0")" && pwd)"; N="$1"; SEED="$2"
ready() {  # on a laptop: only while plugged in and charged a little
  command -v pmset >/dev/null || return 0
  pmset -g batt | grep -q "AC Power" && [ "$(pmset -g batt | grep -oE '[0-9]+%' | tr -d %)" -ge 15 ]
}
part() {
  [ -f "$D/../runs/${N}_$1_$2/result.json" ] && return
  until ready; do sleep 30; done
  K="$1"; G="$2"; shift 2
  "$D/bench.sh" "${N}_${K}_$G" --guis $G "$@" > "$D/../runs/${N}_${K}_$G.log" 2>&1
}
for G in tem300 tem200 sem; do part float $G --placements 3 --seed "$SEED" --level 2; done
for G in tem300 tem200 sem; do part fresh $G --placements 3 --seed "$SEED"; done
grep -H "level . score" "$D"/../runs/${N}_*.log
