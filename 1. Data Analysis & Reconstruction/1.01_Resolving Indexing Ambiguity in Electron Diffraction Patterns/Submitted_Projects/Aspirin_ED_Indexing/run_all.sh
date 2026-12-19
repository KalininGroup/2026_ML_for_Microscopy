#!/bin/bash
# Full pipeline. Usage: ./run_all.sh <folder of .tiff frames>   (default data/raw). Uses 5 CPU cores; a clean rerun took 735 s.
set -e; cd "$(dirname "$0")"; D=${1:-data/raw}; PY=${PY:-.venv/bin/python}; export OMP_NUM_THREADS=1
$PY src/calibrate.py $D results/calibration.json | tee results/calibrate.log      # detector geometry from the cell metric
$PY src/run_real.py $D results/calibration.json results/index                      # index with the cell and with a decoy cell
$PY src/resolve_real.py results > results/resolve_real.log                         # resolve a/c, merge, write HKL/CSV, validation
$PY src/ratio_profile.py results $D                                                # can the metric fix the global label?
$PY src/run_real.py $D results/calibration.json results/index decoy2 && $PY src/false_usable.py
$PY src/completeness.py; $PY src/distortion_before.py
[ -f results/plant_ladder.jsonl ] && $PY src/figures.py || echo "figures skipped: run the planted-truth tests first (results/plant_ladder.jsonl)"
# planted truth: $PY src/plant_test.py <scratch dir> "$(cat plants.json)" plant_ladder.json   (needs data/stack.npy: python -c "import numpy,tifffile,glob;numpy.save('data/stack.npy',numpy.stack([tifffile.imread(f) for f in sorted(glob.glob('data/raw/*.tiff'))]))")
# sealed check (CIF): src/sealed_check.py  -- run once, after the method is frozen
