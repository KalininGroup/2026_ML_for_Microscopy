#!/bin/bash
# The official command as the organisers run it: all 17 specimens drawn in one run. One task = one version and one seed.
#SBATCH -J hk_full
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt_short
#SBATCH --array=0-25
#SBATCH -n 1
#SBATCH -c 4
#SBATCH --mem-per-cpu=4000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/full_%A_%a.out
source /path/to/hakthon/env.sh
SEEDS=(2026 777 4242 101 102 103 104 105); i=$SLURM_ARRAY_TASK_ID; O=$HK/data/full; mkdir -p $O
if [ $i -lt 16 ]; then s=${SEEDS[$((i%8))]}; v=$([ $i -lt 8 ] && echo solution || echo solution_meso); python -m mlm3.hrtem_desc $HK/work/$v.py --seed $s --out $O/${v}__$s.json
elif [ $i -lt 24 ]; then python $HK/work/dev/ceiling_full.py ${SEEDS[$((i-16))]} $O
else s=${SEEDS[$((i-23))]}; python -m mlm3.hrtem $HK/work/solution_track2.py --backend harness --seed $s --positions 1 --out $O/track2__$s.json; fi
