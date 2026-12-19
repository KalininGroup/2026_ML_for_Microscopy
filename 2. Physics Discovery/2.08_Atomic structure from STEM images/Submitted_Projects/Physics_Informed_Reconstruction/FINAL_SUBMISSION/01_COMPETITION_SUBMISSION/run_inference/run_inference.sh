#!/usr/bin/env bash
# PhysSTEM-Recon, Task 2.8: reproduce the frozen competition predictions end to end.
# usage: bash run_inference.sh PATH/TO/test-00000-of-00001.parquet [WORKDIR]
# Tested on macOS 26.6 x86_64 (Intel i9-9880H, 32 GB): Python 3.13.5; 11.5 s/sample/process; peak RSS 0.69 GB.
set -euo pipefail
PARQUET="$1"; WORK="${2:-physstem_run}"; HERE="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$WORK" && cd "$WORK"
# 1. frozen package (GitHub Release asset), verify the archive and all 143 files
[ -f Final_Competition_Frozen.zip ] || curl -fL -o Final_Competition_Frozen.zip https://github.com/zhaoxiaoyu00001/stem-2-8-reconstruction/releases/download/physstem-recon-final-v1/Final_Competition_Frozen.zip
echo "6170c6c7fee494f2160fb55fff8840ed21a053497b1d0e681c0252a49357e607  Final_Competition_Frozen.zip" | shasum -a 256 -c
[ -d Final_Competition_Frozen ] || unzip -q Final_Competition_Frozen.zip
(cd Final_Competition_Frozen && shasum -a 256 -c SHA256SUMS --quiet)
# 2. blind inputs: id, question, image only (needs pyarrow >= 20; set PYARROW_PY to such an interpreter)
"${PYARROW_PY:-python}" "$HERE/prepare_inputs.py" "$PARQUET" inputs
# 3. inference, 2 worker processes, BLAS threads = 1 (resumable: existing outputs are skipped)
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
python -I Final_Competition_Frozen/inference/infer_2209.py inputs/MANIFEST.json out 0 2 > infer_0.log 2>&1 &
python -I Final_Competition_Frozen/inference/infer_2209.py inputs/MANIFEST.json out 1 2 > infer_1.log 2>&1 &
wait
# 4. submission file (one CSV inside the zip; columns id,prediction; prediction = POSCAR with escaped newlines)
python -I Final_Competition_Frozen/inference/make_submission.py out inputs/IDS.json submission.csv.zip
python -I Final_Competition_Frozen/inference/submission_format_validator.py submission.csv.zip
echo "Compare: unzip -p submission.csv.zip | shasum -a 256  ->  expected inner CSV sha256 7395c3559b459095b17a3a1110236778eaf632dba7fea1c4744292f769f6750b"
