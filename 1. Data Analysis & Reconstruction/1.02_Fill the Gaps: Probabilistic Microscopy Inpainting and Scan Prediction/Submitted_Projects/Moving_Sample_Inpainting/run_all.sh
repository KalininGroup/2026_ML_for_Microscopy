#!/usr/bin/env bash
# Reproduce every number and figure in this entry. CPU only.
# With JOBS=44 this takes about 15 minutes.
set -euo pipefail
export OMP_NUM_THREADS=1          # one thread per worker process
JOBS="${JOBS:-3}"
cd "$(dirname "$0")"

# 0. data: unzip the Zenodo archive into data/ (see README for the record)
if [ ! -d data/Images ]; then
  mkdir -p data
  unzip -q -o "${IMAGES_ZIP:-Images.zip}" -d data
fi

# 1. controls on planted truth. Exits non-zero if any control fails, which
#    stops the pipeline before real data is touched.
python3 -I src/controls.py
python3 -I src/check_metrics.py

# 2. give the GP baseline its best kernel, using development data only
python3 -I src/tune_gp.py --jobs "$JOBS" --stride 4

# 3. masked-pixel benchmark, development sessions; also fits the sigma model
#    and the conformal quantiles
python3 -I src/run_bench.py dev  --jobs "$JOBS" --seeds 3

# 4. held-out sessions, run once with every parameter read from
#    results/sigma_model.json
python3 -I src/run_bench.py held --jobs "$JOBS" --seeds 3

# 5. scan prediction, both splits
python3 -I src/run_scanpred.py dev  --jobs "$JOBS"
python3 -I src/run_scanpred.py held --jobs "$JOBS"

# 6. unseen-data check on the TIFF frames (spatial only)
python3 -I src/run_tiff.py --jobs "$JOBS"

# 7a. the seventh damage type, with the method already frozen
python3 -I src/run_pixelruns.py --jobs "$JOBS"

# 7. conditional calibration, and how well motion persists between frames
python3 -I src/recalibrate.py --jobs "$JOBS"
python3 -I src/motion_persistence.py

# 7d. what one frame costs
python3 -I src/time_method.py

# 7c. no truth leaks into the uncertainty model
python3 -I src/check_sigma_leak.py

# 7b. negative control on the headline comparison itself
python3 -I src/gate_negative.py

# 8. tables and figures
python3 -I src/summarise.py
python3 -I src/make_figures.py
