# Reference commands only. Each fit and Hillclimb invocation needs a fresh grant.
# Use a private disposable copy, its root as cwd, preprovisioned dependencies,
# one CPU, nice 15, one thread and an external precharged ledger.
# The remaining lines are comments to prevent accidental batch execution.
# shasum -a 256 -c SHA256SUMS
# export PIP_NO_INDEX=1 UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never PYTHONDONTWRITEBYTECODE=1
# export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# export MOS_ROOT="$PWD" MOS_PYTHON="$(command -v python3)" MOS_RUNS="$PWD/runs"
# Set MOS_INPUTS to the separately authorized private directory with field.npy and historical.csv.
# export MOS_INPUTS="$(cd ../permitted-inputs && pwd)"
# Full fits, one start per command, independent outputs
# nice -n 15 python3 -B replay.py "$MOS_INPUTS/field.npy" "$MOS_RUNS/bounded" --mode bounded
# nice -n 15 python3 -B replay.py "$MOS_INPUTS/field.npy" "$MOS_RUNS/calibrated" --mode calibrated
# nice -n 15 python3 -B replay.py "$MOS_INPUTS/field.npy" "$MOS_RUNS/medoid" --mode medoid
# nice -n 15 python3 -B replay.py "$MOS_INPUTS/field.npy" "$MOS_RUNS/auto" --mode auto
# Saved-output checks, substitute any fitted mode
# nice -n 15 python3 -B verify_outputs.py "$MOS_RUNS/bounded" "$MOS_INPUTS/field.npy" "$MOS_INPUTS/historical.csv"
# Independent omission protocol example, one new fit. Repeat separately per authorized mode and omission.
# nice -n 15 python3 -B replay.py "$MOS_INPUTS/field.npy" "$MOS_RUNS/omit4/medoid" --mode medoid --omit-t 4
# nice -n 15 python3 -B verify_outputs.py "$MOS_RUNS/omit4/medoid" "$MOS_INPUTS/field.npy" "$MOS_INPUTS/historical.csv"
# Omission IDs 4 and 14 for bounded, calibrated, medoid. IDs 3, 25 and 5 also allow auto.
# Optional saved full-fit Hillclimb 0.8.2, one start each. Trace penalty only. No optimizer.
# (cd verify && nice -n 15 hillclimb verify mos --repeat 1)
# (cd verify && nice -n 15 hillclimb verify mos --repeat 1 --solution "$PWD/calibrated.py")
# (cd verify && nice -n 15 hillclimb verify mos --repeat 1 --solution "$PWD/medoid.py")
# (cd verify && nice -n 15 hillclimb verify mos --repeat 1 --solution "$PWD/auto.py")
