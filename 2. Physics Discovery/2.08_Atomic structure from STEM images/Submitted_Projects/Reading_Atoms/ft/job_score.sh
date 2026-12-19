#!/bin/bash
# usage: sbatch job_score.sh ft_xxx_k8.jsonl ft_xxx_k0.jsonl ...   (paths relative to ft/)
#SBATCH -A nua10_cr_default
#SBATCH -p standard
#SBATCH -c 6
#SBATCH --mem=16G
#SBATCH -t 01:00:00
#SBATCH -J t28_score
#SBATCH -o /scratch/ypz5502/hackathon_2.8/ft/logs/score_%j.log
cd /scratch/ypz5502/hackathon_2.8/ft
export HF_HUB_DISABLE_PROGRESS_BARS=1 OMP_NUM_THREADS=1
P=../venv/bin/python
for f in "$@"; do
  ( $P ../fewshot/evaluate.py "$f" > "score_${f%.jsonl}.txt" 2>&1
    $P ../fewshot/eval_cdvae.py "$f" >> "score_${f%.jsonl}.txt" 2>&1 ) &
done
wait
for f in "$@"; do grep -v -i warn "score_${f%.jsonl}.txt"; done
