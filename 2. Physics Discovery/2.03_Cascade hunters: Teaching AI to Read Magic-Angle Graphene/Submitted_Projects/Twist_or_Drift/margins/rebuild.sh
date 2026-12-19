#!/usr/bin/env bash
# Clean rebuild of both locked tests in WORK_DIR, followed by a field-by-field comparison with the shipped statistics.
# Resumable: with BUDGET (seconds per fitting step) set, run it again until it prints REBUILD IDENTICAL.
#
#   PYTHONPATH=/path/to/package/src CASCADE_HUNTERS_DATA=/path/to/data \
#       bash rebuild.sh OFFGRID_DIR BOUNDARY_DIR WORK_DIR
#
# OFFGRID_DIR holds the eight in-range IPT runs (ipt_101_60_80.npz ...), BOUNDARY_DIR the four out-of-range runs.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"; off="$1"; bnd="$2"; work="$3"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMBA_NUM_THREADS=1
mkdir -p "$work"
for f in mcommon.py run_test.py analyze.py confirm2.py PREREG.md PREREG_C2.md LOCK.json LOCK_C2.json; do
    cp "$here/$f" "$work/$f"
done
cd "$work"
python run_test.py --offgrid "$off" --boundary "$bnd" --out stats.jsonl --budget "${BUDGET:-100000}" | tail -1
python analyze.py --stats stats.jsonl --out summary.json --table TABLE.md --expect-rows 248
python confirm2.py --run --budget "${BUDGET:-100000}" | tail -1
python confirm2.py --analyze > /dev/null
python "$here/verify2.py" --compare-main "$work/stats.jsonl" --compare-c2 "$work/confirm2_stats.jsonl" --out "$work/verify2_rebuild.json" | tail -3
cmp summary.json "$here/summary.json"
cmp TABLE.md "$here/TABLE.md"
cmp confirm2_summary.json "$here/confirm2_summary.json"
echo "REBUILD IDENTICAL"
