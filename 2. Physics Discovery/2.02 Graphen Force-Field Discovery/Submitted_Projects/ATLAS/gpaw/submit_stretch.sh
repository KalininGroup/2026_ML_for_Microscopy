#!/bin/bash
# Submit the Si-C stretch scan and the extra distortion sets on the Slurm cluster
# (needs a finished relax.py SiC3 at ecut 612). All jobs are independent and run in parallel.
#   bash submit_stretch.sh          10 jobs:
#                                     frozen stretch (11 r, 1 job) + relaxed stretch (5 r, 1 job each)
#                                     in-plane Si scan (8 points) + out-of-plane Si scan (5 points)
#                                     rattles 10 x 0.15 A + 10 x 0.25 A (1 job each)
#   bash submit_stretch.sh --all    same, but relaxed stretch at all 11 r
# When everything has finished:  python fit_stretch.py   (tables, fit, plot, export/*.extxyz)
set -eo pipefail
cd "$(dirname "$0")"
mkdir -p logs

relaxed=(1.62 1.70 1.76 1.90 2.10)
[[ "${1:-}" == "--all" ]] && relaxed=(1.55 1.62 1.68 1.72 1.766 1.80 1.86 1.95 2.10 2.30 2.60)

sub() { local name=$1; shift; echo "$name: job $(sbatch --parsable --job-name="$name" job.sh stretch_scan.py "$@")"; }

sub stretch_frozen      frozen
for r in "${relaxed[@]}"; do
    sub "stretch_relaxed_${r}" relaxed --points "$r"
done
sub scan_inplane        inplane
sub scan_outofplane     outofplane
sub rattle_0.15         rattle --stdev 0.15 --n 10
sub rattle_0.25         rattle --stdev 0.25 --n 10
echo "Check with:  squeue -u \$USER    and    tail -f logs/bfgs_stretch_r<r>.log"
