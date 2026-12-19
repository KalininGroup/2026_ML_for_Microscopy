#!/usr/bin/env bash
# Full reproduction (RTX 3060: ~3 h).  Requires the challenge images in data/raw_download/AI_DIC/.
set -euo pipefail
PY=${PY:-python}
cd "$(dirname "$0")/.."
# 1) synthetic data (train: procedural + BMP reference crops; test: TIF reference crops; FEM test)
for s in 1 2 3; do $PY scripts/gen_synth.py --split train --n 4000 --size 128 --shard 1000 --seed $s & done; wait
$PY scripts/gen_synth.py --split test --n 270 --size 256 --shard 270 --seed 0
$PY scripts/gen_synth.py --split fem  --n 80  --size 256 --shard 80  --seed 0
# 2) ensemble of 3 RefineNets. Final (v3) recipe per seed: ~2000 steps from scratch (we used a
#    20-min run, 3 seeds in parallel on one RTX 3060), then 30 min with heavy SEM-like noise
#    augmentation on 40 % of the samples (needed for the noisy x2500 image).
for s in 0 1 2; do $PY scripts/train.py --seed $s --minutes 20 --bs 16 --out models/v2a_s$s.pt & done; wait
for s in 0 1 2; do $PY scripts/train.py --seed $((s+30)) --minutes 30 --bs 16 --lr 2e-4 --heavy_noise 0.4 --init models/v2a_s$s.pt --out models/refine_s$s.pt & done; wait
# 3) benchmarks
$PY scripts/benchmark_synth.py
$PY scripts/benchmark_synth.py --data data/synth/fem/shard_000.npz --tag _fem
$PY scripts/uncertainty_eval.py
$PY scripts/hybrid_eval.py
$PY scripts/tta_eval.py
# 4) specimen-specific fine-tuning (reference image is known before the test)
$PY scripts/gen_synth.py --split train_tif --n 3000 --size 128 --shard 1000 --seed 7
$PY scripts/train.py --seed 10 --minutes 8 --bs 16 --lr 1.5e-4 --heavy_noise 0.2 --init models/refine_s0.pt --data data/synth/train_tif --out models/specimen_tif.pt
$PY scripts/specimen_eval.py
# 5) real pairs, live demo, figures, docs
$PY scripts/run_real.py
$PY scripts/real_extra.py
$PY scripts/pyramid_eval.py
$PY scripts/timing.py
$PY scripts/live_pipeline.py --make_demo          # builds the demo series and runs reference mode
$PY scripts/live_pipeline.py --mode incremental
$PY scripts/make_figures.py
$PY scripts/make_real_figures.py
$PY scripts/build_docs.py
