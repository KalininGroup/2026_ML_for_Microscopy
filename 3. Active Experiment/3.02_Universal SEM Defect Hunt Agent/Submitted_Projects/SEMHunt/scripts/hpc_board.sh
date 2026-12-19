#!/bin/bash
# A local-simulator scoreboard on a compute node of the UConn Storrs cluster (no server contact, no key): the
# public page runs in Chromium with software rendering, inside Microsoft's Playwright container (the nodes lack
# the libraries a browser needs). Arguments are those of scripts/scoreboard.py; BOARD_CMD replaces the script.
# First use pulls the image (2 GB) and installs numpy, scipy etc. beside it, all under pw/ beside the package's folder.
# The Slurm account comes from the launcher (sbatch --account=...).
#SBATCH --partition=general
#SBATCH --exclude=cn[473-479]
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --nodes=1
#SBATCH --time=01:00:00
#SBATCH --mem=48G
#SBATCH --job-name=semboard
#SBATCH --output=runs/board_%j.out
cd "$SLURM_SUBMIT_DIR" || exit 1
PW=$(dirname "$PWD")/pw; mkdir -p $PW/site $PW/tmp
export APPTAINER_CACHEDIR=$PW/cache APPTAINER_TMPDIR=$PW/tmp
echo "node $(hostname | cut -d. -f1), $(nproc) cores, $(date '+%H:%M:%S'), arguments: $*"
[ -f $PW/playwright.sif ] || apptainer pull $PW/playwright.sif docker://mcr.microsoft.com/playwright/python:v1.49.1-noble 2>&1 | tail -2
RUN="apptainer exec --bind /scratch,/gpfs --env PYTHONPATH=src:scripts:$PW/site --env SEMHUNT_PAGE=$PWD/third_party_page/index.html --env SEMHUNT_ANGLE=${SEMHUNT_ANGLE:-swiftshader} --env PYTHONDONTWRITEBYTECODE=1 $PW/playwright.sif"
[ -d $PW/site/numpy ] || $RUN python3 -m pip install -q --target $PW/site "numpy>=1.26" "scipy>=1.11" "httpx>=0.27" "pillow>=10" "websockets>=13" 2>&1 | tail -2
$RUN python3 ${BOARD_CMD:-scripts/scoreboard.py} "$@"
echo "done $(date '+%H:%M:%S')"
