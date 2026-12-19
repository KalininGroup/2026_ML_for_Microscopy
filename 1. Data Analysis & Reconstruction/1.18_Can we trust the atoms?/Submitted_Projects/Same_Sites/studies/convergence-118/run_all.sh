#!/bin/sh
# Gate, then both parts, one GPU process at a time. Finished renders are skipped, so this can be restarted.
# Needs the pinned abTEM runtime as RT and the folder that holds CuPy as GPU118.
cd "$(dirname "$0")"
: "${RT:?set RT to the python of the pinned abTEM runtime}" "${GPU118:?set GPU118 to the folder that holds CuPy}"
export GPU118
[ -f gate.json ] || "$RT" -I -B render.py gate > gate.log 2>&1 || { echo GATE FAILED; tail -5 gate.log; exit 1; }
"$RT" -I -B render.py configs >> configs.log 2>&1 || { echo CONFIGS FAILED; tail -5 configs.log; exit 1; }
"$RT" -I -B render.py focus >> focus.log 2>&1 || { echo FOCUS FAILED; tail -5 focus.log; exit 1; }
echo RENDERS DONE
