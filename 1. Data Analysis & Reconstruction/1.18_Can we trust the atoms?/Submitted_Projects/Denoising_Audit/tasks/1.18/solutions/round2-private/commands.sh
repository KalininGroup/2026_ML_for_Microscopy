# Reference commands only. Each fit and Hillclimb invocation needs a fresh grant.
# Use a private disposable copy, its root as cwd, preprovisioned dependencies,
# one CPU, nice 15, one thread and an external precharged ledger.
# The remaining lines are comments to prevent accidental batch execution.
# shasum -a 256 -c SHA256SUMS
# export PIP_NO_INDEX=1 UV_OFFLINE=1 UV_PYTHON_DOWNLOADS=never PYTHONDONTWRITEBYTECODE=1
# export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
# export ATOM_ROOT="$PWD/runs"
# Lead confirmation, four starts. Each seed requires gauss1 first.
# nice -n 15 python3 -B replay.py "$ATOM_ROOT" 40118100 gauss1
# nice -n 15 python3 -B replay.py "$ATOM_ROOT" 40118100 raw1
# nice -n 15 python3 -B replay.py "$ATOM_ROOT" 40118100 simple1
# nice -n 15 python3 -B replay.py "$ATOM_ROOT" 40118100 crystal1
# Review, six starts. Two frozen seeds, three arms each.
# nice -n 15 python3 -B replay.py "$ATOM_ROOT" 40118500 gauss1
# nice -n 15 python3 -B replay.py "$ATOM_ROOT" 40118500 simple1
# nice -n 15 python3 -B replay.py "$ATOM_ROOT" 40118500 crystal1
# nice -n 15 python3 -B replay.py "$ATOM_ROOT" 40118501 gauss1
# nice -n 15 python3 -B replay.py "$ATOM_ROOT" 40118501 simple1
# nice -n 15 python3 -B replay.py "$ATOM_ROOT" 40118501 crystal1
# Saved review rematching, all quotas, cohort losses and intervals
# nice -n 15 python3 -B verify_review.py "$ATOM_ROOT"
# Optional saved-assignment Hillclimb 0.8.2, one start each. No optimizer.
# export ATOM_SEED=40118501
# (cd verify && nice -n 15 hillclimb verify atoms --repeat 1)
# (cd verify && nice -n 15 hillclimb verify atoms --repeat 1 --solution "$PWD/simple1.py")
# (cd verify && nice -n 15 hillclimb verify atoms --repeat 1 --solution "$PWD/crystal1.py")
# Substitute ATOM_SEED=40118500 or 40118100 for their respective saved outputs.
# raw1.py applies only to 40118100.
