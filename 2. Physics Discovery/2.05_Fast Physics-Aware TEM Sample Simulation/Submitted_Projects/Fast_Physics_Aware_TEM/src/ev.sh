# submit one evaluation and wait up to LIM*10 s: MOD TAG from the environment of this script
cd /path/to/hakthon; source env.sh
export MOD=$1 TAG=$2 SEL="$4"; N=$3
rm -rf data/$TAG
J=$(sbatch --parsable --array=0-$((N-1)) work/eval.slurm 2>/dev/null | tail -1); echo job $J
for i in $(seq 1 ${LIM:-24}); do sleep 10; [ $(ls data/$TAG/*.json 2>/dev/null | wc -l) -ge $N ] && break; done
echo "$(ls data/$TAG/*.json | wc -l) of $N after $((i*10)) s"
python work/summary.py data/$TAG