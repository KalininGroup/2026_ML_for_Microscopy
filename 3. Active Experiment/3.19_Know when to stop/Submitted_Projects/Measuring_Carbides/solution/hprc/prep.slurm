#!/bin/bash
#SBATCH --job-name=mh3_prep
#SBATCH --account=YOUR_ACCOUNT
#SBATCH --time=01:00:00
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH --output=%x_%j.out
# Full HCCI archive -> v3 extra training regions ($SCRATCH/michack3/extras).
source "$SCRATCH/michack3/code/solution/hprc/_env.sh"
set -euo pipefail
echo "md5 $(md5sum "$MH3/data/HCCI.zip" | cut -d' ' -f1) (published ecd4e3bf92ebdf75b201f2ebd1b3e7ee)"
[ "$(md5sum "$MH3/data/HCCI.zip" | cut -d' ' -f1)" = ecd4e3bf92ebdf75b201f2ebd1b3e7ee ]
python prepare_full.py "$MH3/data/HCCI.zip" "$MH3/extras" --workers 16
