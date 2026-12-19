# One acquisition day held out at a time, two seeds; threshold .3 fixed beforehand. Run from the repository root, after tables.sh.
. venv325/bin/activate; cd challenges/c3_25_sem_autofocus; export OMP_NUM_THREADS=1
python - <<P
import json
days=[("03-29",1,7),("04-03",8,13),("08-24",14,15),("08-27",16,17),("10-08",18,24),("10-29",25,31),("10-31",32,40)]
json.dump(dict(folds=[dict(fold=i,day=d,val=[f"vol_{k:02d}" for k in range(a,b+1)]) for i,(d,a,b) in enumerate(days)]),open("folds_days.json","w"))
P
for s in 0 1; do for f in 0 1 2 3 4 5 6; do python belief2.py $f 3000 $s lite days 2>&1 | grep --line-buffered -E "DONE|VOL|Error" & done; done
wait
python - <<P
import json,numpy as np
for s in (0,1):
    R=[json.load(open(f"../../outputs/3.25/belief2_days{s}_lite_f{f}.json")) for f in range(7)]
    for t in ("0.15/6","0.3/6","0.5/6"):
        a=np.array([r[t] for r in R]); print("DAYS seed",s,t,"all",((a[:,:4]*a[:,4:]).sum(0)/a[:,4].sum()).round(3),"by day",a[:,0].round(3))
P
echo DAYS DONE
