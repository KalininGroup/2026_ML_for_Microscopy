#!/usr/bin/env bash
# Runs Multiwfn without a GUI, feeding the menu answers through standard input.
# Usage: printf '2\n2\n3\n7\n0\n-10\nq\n' | scripts/multiwfn_run.sh molecule.wfx > multiwfn.log
# - The binary needs libXm.so.4 (Motif), missing on the system: it is taken from the conda environment `motif`
#   (created with `conda create -n motif -c conda-forge openmotif`).
# - Output is capped at 1 MB and time at MULTIWFN_TIMEOUT s: a wrongly answered menu can loop forever.
set -euo pipefail
MW="${MULTIWFN_DIR:-$HOME/soft/multiwfn/Multiwfn_2026.9.20_bin_Linux}"
ulimit -s unlimited 2>/dev/null || true   # sin esto, el potencial con def2-TZVP se cae (SIGSEGV en LIBRETA, 16-12)
export Multiwfnpath="$MW" OMP_STACKSIZE=1000M OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export LD_LIBRARY_PATH="$HOME/miniconda3/envs/motif/lib:${LD_LIBRARY_PATH:-}"
cd "$(dirname "$(realpath "$1")")"
timeout "${MULTIWFN_TIMEOUT:-600}" nice -n 19 "$MW/Multiwfn" "$(basename "$1")" 2>&1 | head -c 1000000
