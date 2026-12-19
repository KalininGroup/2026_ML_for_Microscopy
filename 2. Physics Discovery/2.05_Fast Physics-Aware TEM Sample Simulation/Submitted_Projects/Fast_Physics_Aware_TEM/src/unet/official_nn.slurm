#!/bin/bash
#SBATCH -J hk_offnn
#SBATCH -A YOUR_ACCOUNT
#SBATCH -p deflt_short
#SBATCH --array=0-67
#SBATCH -n 1
#SBATCH -c 8
#SBATCH --mem-per-cpu=3000
#SBATCH -t 00:30:00
#SBATCH -o /path/to/hakthon/logs/offnn_%A_%a.out
source /path/to/hakthon/env.sh; export OMP_NUM_THREADS=8 HK_CKPT=$HK/data/unet2/last.pt HK_BEAMNET=$HK/data/beamnet
[ $(ls $HK/data/beamnet2/*.pt 2>/dev/null | wc -l) = 3 ] && export HK_BEAMNET=$HK/data/beamnet2
S=($(python -c "from mlm3 import hrtem_desc as h; print(*h.SAMPLES)")); i=$SLURM_ARRAY_TASK_ID; s=${S[$((i%17))]}; seed=$([ $((i/17%2)) = 0 ] && echo 777 || echo 4242)
if [ $i -lt 34 ]; then O=$HK/data/offnn_t1; mkdir -p $O; python -m mlm3.hrtem_desc $HK/work/unet/solution_unet.py --samples $s --seed $seed --out $O/solution_unet__${s}__$seed.json
else O=$HK/data/offnn_t2; mkdir -p $O; python -m mlm3.hrtem $HK/work/unet/solution_unet_track2.py --backend harness --samples $s --seed $seed --positions 2 --out $O/solution_unet_track2__${s}__$seed.json; fi
