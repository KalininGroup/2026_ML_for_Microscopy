#!/usr/bin/env bash
PY=${PY:-python}
cd "$(dirname "$0")/.."
run() { local n=$1; shift; echo "[$(date +%H:%M:%S)] start $n"; "$@" > results/logs/$n.log 2>&1; local rc=$?; echo "[$(date +%H:%M:%S)] done $n (exit $rc)"; }
run uncertainty $PY scripts/uncertainty_eval.py
run real_extra $PY scripts/real_extra.py
run live_demo $PY scripts/live_pipeline.py --make_demo
run live_incr $PY scripts/live_pipeline.py --mode incremental
run hybrid $PY scripts/hybrid_eval.py
run timing_ai $PY scripts/timing.py --skip_dic
run figs $PY scripts/make_figures.py
echo ALL DONE
