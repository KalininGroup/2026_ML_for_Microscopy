# Three variants of the network, five folds each, on one GPU; `old` only evaluates the networks of train.sh again. Run from the repository root.
. venv325/bin/activate; cd challenges/c3_25_sem_autofocus; export OMP_NUM_THREADS=1
for k in bands lite sharp old; do for f in 0 1 2 3 4; do python belief2.py $f 3000 0 $k 2>&1 | grep --line-buffered -v Warn & done; done
wait
python - <<P
import json,numpy as np
for k in ("old","bands","lite","sharp"):
    R=[json.load(open(f"../../outputs/3.25/belief2_{k}_f{f}.json")) for f in range(5)]
    for t in R[0]:
        a=np.array([r[t] for r in R]); print("ALL",k,t,"exact %.3f images %.1f within1 %.3f left %.3f"%tuple((a[:,:4]*a[:,4:]).sum(0)/a[:,4].sum()))
P
echo TRAIN2 DONE
