#!/usr/bin/env bash
# Reproduce every number and figure in this entry. One machine, CPU only.
# Measured wall time with OMP_NUM_THREADS=3: 1 min 33 s on an idle 20-core
# machine, about 8 minutes when that machine was heavily loaded. Roughly half of
# it reads the 1.3 GB instantaneous-frequency cube.
set -euo pipefail
export OMP_NUM_THREADS=3
cd "$(dirname "$0")"

if [ ! -f data/instfreq.npy ]; then
  echo "Put the Zenodo files (DOI 10.5281/zenodo.24968106) in data/ first:"
  echo "  instfreq.npy tfp.npy shift.npy topo.npy PL_brightness_ROI.npy"
  echo "  PL_brightness_raw.txt wrinkle705.ibw wrinkle_region_kpfm.ibw"
  exit 1
fi

python3 -I src/00_features.py          # trEFM feature extraction
python3 -I src/01_controls.py          # control battery, must print 6 of 6
python3 -I src/02_predict.py           # measured PL: all headline numbers
python3 -I src/04_matched_null.py      # strictly matched null for the offset search
python3 -I src/03_figures.py           # figures 2 to 5
echo "done. numbers in results/, figures in figures/"
