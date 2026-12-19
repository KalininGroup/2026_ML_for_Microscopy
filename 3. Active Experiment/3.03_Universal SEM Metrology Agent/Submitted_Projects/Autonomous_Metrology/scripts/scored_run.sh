#!/usr/bin/env bash
# SCORED run of several challenges in a row, scripted mode, on ONE operator key.
#
#   scripts/scored_run.sh SEMTWIN_KEY um-lens-diameter um-mems-pitch um-mems-width um-mems-gap
#
# Each challenge has ONE attempt per key and no restart. Nothing here answers a prompt for you: the orchestrator asks
# twice per challenge (start the clock? / submit this value?), and the clock runs while the second question waits.
# The sequence stops at the first challenge that is not accepted (wrong value, nothing submitted, or a crash), so its
# frames can go through scripts/replay_live.py before the next attempt is spent.
# Run it from a terminal: without one the prompts read "no" and nothing starts.
set -u
cd "$(dirname "$0")/.."

if [ $# -lt 2 ]; then
  echo "usage: scripts/scored_run.sh <SEMTWIN_KEY|SEMTWIN_KEY2|SEMTWIN_KEY3> <challenge-id> [<challenge-id> ...]" >&2
  exit 2
fi
if [ ! -t 0 ]; then
  echo "scored_run.sh needs a terminal for the y/N prompts; nothing started" >&2
  exit 2
fi
export SEMTWIN_KEY_NAME="$1"; shift
export MICROSCOPY_RAW_FRAMES=1  # full 16-bit frames in the trace: a failed run can be replayed

echo "key: $SEMTWIN_KEY_NAME   challenges, in order: $*"
uv run python scripts/preflight_scored.py "$SEMTWIN_KEY_NAME" || exit 2

while [ $# -gt 0 ]; do
  c="$1"; shift
  echo
  echo "================ $c  ($SEMTWIN_KEY_NAME) ================"
  uv run python -m microscopy.orchestrator --challenge "$c" --mode scripted --live --i-mean-it
  rc=$?
  if [ $rc -ne 0 ]; then
    echo
    echo "STOPPED after $c (exit $rc: 3 = server said wrong, 4 = nothing submitted, other = crash)."
    echo "Not run: ${*:-none}"
    exit $rc
  fi
done
echo
uv run python scripts/preflight_scored.py "$SEMTWIN_KEY_NAME"
