"""Reproduce the organiser baseline on dev (and test) with the vendored code + official scorer."""
import sys, os; sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))) if os.path.basename(os.path.dirname(os.path.abspath(__file__)))=="_checks" else os.path.dirname(os.path.abspath(__file__)))
import common, csv, time, json
import cascade_hunters as ch
from cascade_hunters.baseline import Baseline
from cascade_hunters import score as S
t=time.time(); B = Baseline(); print("baseline built", time.time()-t)
for split in ("dev", "test"):
    rows=[]
    for pid in ch.pseudo_ids(split):
        pe = ch.load_pseudo(pid, split); p = B.predict(pe["didv"], pe["gate"])
        rows.append(dict(id=pid, theta=p["theta"], eps=p["eps"], w0w1=p["w0w1"]))
    with open(f"{common.SOL}/predictions/baseline_{split}.csv","w",newline="") as f:
        w=csv.DictWriter(f, fieldnames=["id","theta","eps","w0w1"]); w.writeheader(); w.writerows(rows)
res = S.score(S._read(f"{common.SOL}/predictions/baseline_dev.csv"), ch.dev_answers()); print(S.report(res))
json.dump(res, open(f"{common.SOL}/predictions/baseline_dev_score.json","w"), indent=1)
import os
_org = f"{common.SOL}/predictions/baseline_dev_organiser.csv"  # optional: the organisers' submissions/baseline_dev.csv
if os.path.exists(_org):
    res2 = S.score(S._read(_org), ch.dev_answers()); print("organiser csv:"); print(S.report(res2))
