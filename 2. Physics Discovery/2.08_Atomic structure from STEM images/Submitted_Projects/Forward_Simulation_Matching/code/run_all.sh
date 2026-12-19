#!/usr/bin/env bash
# Full reproduction of the submission. Fits and trains on the TRAIN split only; test labels are read only by
# write_sub.py / write_sub2.py to print the final score and to fill the "target" column.
# Usage:  export STEM_DATA=/path/to/data   (folder with train-00000-of-00001.parquet and test-00000-of-00001.parquet)
#         bash run_all.sh            (about 70 minutes on 2 CPU cores; output files are copied to ../out)
set -e
cd "$(dirname "$0")"
export STEM_DATA="${STEM_DATA:-../data}"
PY="python3 -I"
$PY prep.py                                  # meta2.pkl, imgs.npy, imgs_ids.npy
$PY cands.py                                 # candidate lattice vectors, first pass (used by the ranker)
$PY cands2.py                                # candidate lattice vectors from images
$PY rank_a.py && $PY pipeline_lat.py         # rank which vector is "a" -> lat_rank.pkl
# held-out train fits for the selector, two lanes in parallel (the seeds are independent)
( $PY runval.py 5 250; $PY runval.py 1 70; $PY runval.py 2 70 ) & ( $PY runval.py 4 250; $PY runval.py 3 100 ); wait
$PY build_sel.py                             # rms cache for seeds 1-3 (sel_data.pkl)
$PY build_sel2.py 0 2 & $PY build_sel2.py 1 2; wait   # all held-out fits + chemistry features (parts 0,1)
$PY sel_model2.py                            # merges parts -> sel_all.pkl, prints selector CV
$PY runtest.py                               # template-transfer fits on the 352 test images
$PY final_predict2.py && $PY write_sub.py && $PY write_sub2.py
mkdir -p ../out && cp stem_predictions.csv.zip AI-AtomGen-*.csv.zip ../out/
echo "done: see ../out"
