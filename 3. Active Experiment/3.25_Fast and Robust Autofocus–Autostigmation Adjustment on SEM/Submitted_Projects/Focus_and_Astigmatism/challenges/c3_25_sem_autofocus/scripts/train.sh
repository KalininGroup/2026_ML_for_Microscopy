# First version: five folds side by side on one GPU. $TAG, $STEPS, $SEED are set here. Run from the repository root, after tables.sh.
TAG=a; STEPS=6000; SEED=0
. venv325/bin/activate; cd challenges/c3_25_sem_autofocus
export OMP_NUM_THREADS=2
for f in 0 1 2 3 4; do python belief.py $f $STEPS $SEED $TAG 2>&1 | grep --line-buffered -v Warn & done
wait
python - <<P
import json,numpy as np
R=[json.load(open(f"../../outputs/3.25/belief_${TAG}_f{f}_s${SEED}.json")) for f in range(5)]
for t in R[0]:
    n=np.array([r[t]["n"] for r in R]); print("tau",t,*[f"{k} {np.sum([r[t][k]*m for r,m in zip(R,n)])/n.sum():.3f}" for k in ("exact","steps","within1","left","synthetic")],"per-volume mean %.3f"%np.mean([x for r in R for x in r[t]["by_volume"]]))
P
ls -la ../../outputs/3.25/*.pt; echo TRAIN DONE
