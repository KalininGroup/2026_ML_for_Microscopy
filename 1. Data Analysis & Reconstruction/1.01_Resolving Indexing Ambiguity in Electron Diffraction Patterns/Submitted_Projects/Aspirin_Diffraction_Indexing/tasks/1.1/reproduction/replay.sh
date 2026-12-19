#!/usr/bin/env bash
# One-command replay: raw frames -> spots -> indexing -> integration -> a/c resolution
# -> merged h,k,l,I table -> blind structure solution.  The reference CIF is never read.
# Usage: ./replay.sh OUTDIR [NPROC]
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
RAW="$(realpath "${ASPIRIN_RAW:?Set ASPIRIN_RAW to the directory of 664 TIFF files}")"
export LC_ALL=C
check_raw() {
  local digest
  digest=$(cd "$RAW" && sha256sum *.tiff | sha256sum)
  if [[ ${digest%% *} != 06fb103e3aaaaf31ccc8b9a24bc3ad57a1b24bcdb00a73907d7ce3469b0b0c7e ]]; then
    echo "Raw frame names or bytes differ from the 664-frame release" >&2
    exit 1
  fi
}
check_raw
OUT="$(realpath -m "$1")"; NPROC="${2:-2}"
PY="${PYTHON:-python3}"
[ -e "$OUT" ] && { echo "refusing to overwrite $OUT" >&2; exit 2; }
mkdir "$OUT"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
cd "$HERE"
{
  echo "replay started $(date -u +%FT%TZ) on $(hostname)"
  echo "raw dir: $RAW"
  (cd "$RAW" && ls *.tiff | wc -l | sed 's/^/tiff count: /')
  (cd "$RAW" && sha256sum *.tiff | sha256sum | sed 's/^/sha256 of raw checksum list: /')
  "$PY" - <<'PYV'
import sys, numpy, scipy, PIL, rdkit, cctbx, libtbx.version
print('python', sys.version.split()[0], '| numpy', numpy.__version__, '| scipy', scipy.__version__, '| pillow', PIL.__version__, '| rdkit', rdkit.__version__)
try:
    from importlib.metadata import version
    print('cctbx-base', version('cctbx-base'))
except Exception as e:
    print('cctbx version lookup:', e)
PYV
} | tee "$OUT/replay.log"
run() { echo "== $*" | tee -a "$OUT/replay.log"; "$@" 2>&1 | tee -a "$OUT/replay.log"; }
run nice -n 10 "$PY" asprec/run_spots.py "$RAW" "$OUT/spots.pkl" "$NPROC"
run nice -n 10 "$PY" asprec/run_index.py "$OUT/spots.pkl" "$OUT/index.pkl" "$NPROC"
run nice -n 10 "$PY" asprec/run_integrate.py "$RAW" "$OUT/spots.pkl" "$OUT/index.pkl" "$OUT/integ.pkl" "$NPROC"
run nice -n 10 "$PY" -m asprec.pipeline "$OUT/integ.pkl" "$OUT/export" "$NPROC"
run nice -n 10 "$PY" solve/solve.py "$OUT/export/reflections_hkl.csv" --out "$OUT/solution_primary" --tries 16 --seed 1
run nice -n 10 "$PY" solve/solve.py "$OUT/export/reflections_hkl_alternate_ac_exchanged.csv" --out "$OUT/solution_alternate" --tries 16 --seed 1
(cd "$OUT" && sha256sum export/*.csv export/pipeline_report.json solution_*/model_*.cif solution_*/solve_summary.json > SHA256SUMS)
check_raw
(cd "$OUT" && sha256sum -c <<'EXPECTED'
497cf3cf03a52d94d289b74a9082c082cce4464c25e373a739a0080f761bc04d  export/reflections_hkl.csv
717880005c6ac94e53f78f7ea0e3440b42c829e58be86b52f7dd35a65cd839a8  export/reflections_hkl_alternate_ac_exchanged.csv
EXPECTED
)
echo "replay finished $(date -u +%FT%TZ)" | tee -a "$OUT/replay.log"
