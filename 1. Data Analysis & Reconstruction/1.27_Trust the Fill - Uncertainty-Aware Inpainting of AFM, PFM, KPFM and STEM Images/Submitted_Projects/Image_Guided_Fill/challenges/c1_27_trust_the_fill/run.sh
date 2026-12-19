#!/bin/bash
# Everything except the scoring server. Needs the server's masked images in data/1.27/masked (see the README).
set -e
cd "$(dirname "$0")"; export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
DEVICE=cpu python twins.py                                  # images of the same place, kept together in the training groups
python learn.py prepare 28                                  # practice holes and their Gaussian-process fills (GPU, at most 28 minutes)
for f in 0 1 2 3 4; do python learn.py train $f 5; done     # the network, five groups, 5 minutes each (GPU)
DEVICE=cpu python evaluate.py practice
DEVICE=cpu python twins.py                                  # again, now also the network's gain against similarity
python baselines.py                                         # tuned baselines (GPU)
DEVICE=cpu python weighted_average.py                       # distance-weighted average, table of all baselines; 4 processes
DEVICE=cpu python lines.py                                  # skipped lines: linear and cubic interpolation, corrected std
DEVICE=cpu python evaluate.py classical                     # 4 processes
DEVICE=cpu python evaluate.py fill
DEVICE=cpu python figure.py
# then, with gradio_client installed: for n in biharm tv gp net; do python submit.py $n; done; python server_table.py
