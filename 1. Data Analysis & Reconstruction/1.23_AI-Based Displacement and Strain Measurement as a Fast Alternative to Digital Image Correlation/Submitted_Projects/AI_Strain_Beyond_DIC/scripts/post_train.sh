#!/usr/bin/env bash
# Everything after training, chained; each step logs to results/logs/<step>.log
PY=${PY:-python}
cd "$(dirname "$0")/.."
mkdir -p results/logs
run() { local n=$1; shift; echo "[$(date +%H:%M:%S)] start $n"; "$@" > results/logs/$n.log 2>&1; local rc=$?; echo "[$(date +%H:%M:%S)] done $n (exit $rc)"; }
rm -rf results/cache
run bench_test $PY scripts/benchmark_synth.py &
run bench_fem $PY scripts/benchmark_synth.py --data data/synth/fem/shard_000.npz --tag _fem --no_cache &
run train_specimen $PY scripts/train.py --seed 10 --minutes 8 --bs 16 --lr 1.5e-4 --heavy_noise 0.2 --init models/refine_s0.pt --data data/synth/train_tif --out models/specimen_tif.pt &
wait
run uncertainty $PY scripts/uncertainty_eval.py
run specimen $PY scripts/specimen_eval.py
run hybrid $PY scripts/hybrid_eval.py
run tta $PY scripts/tta_eval.py
run real $PY scripts/run_real.py
run live_demo $PY scripts/live_pipeline.py --make_demo
run live_incr $PY scripts/live_pipeline.py --mode incremental
run timing $PY scripts/timing.py
run figs $PY scripts/make_figures.py
run figs_real $PY scripts/make_real_figures.py
echo ALL DONE
