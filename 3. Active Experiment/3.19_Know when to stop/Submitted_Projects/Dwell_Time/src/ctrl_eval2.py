import numpy as np, json, collections
from v3lib import *
from controller import control, index
U = dev_units(); IDX = index(U)
rows = collections.defaultdict(list)
for tr, te in folds_double(U):
    E, m = fit_estimators(tr)
    for u in te:
        for name, kw in [("start20, accept/abstain (no dwell)", dict(start20=True, allow_dwell=False)),
                         ("start20, + dwell", dict(start20=True))]:
            r = control(u, E, m, IDX, **kw)
            if r is None: continue
            rows[name].append(dict(err=abs(r["est"]-u["ref"])*100, accepted=r["accepted"], specimen=u["specimen"], cost=r["cost"], trace=">".join(r["trace"])))
# de-duplicate: start20 runs once per (inst, region) is what matters; each 20 kV start is repeated for every starting voltage
for name, rr in rows.items():
    print(fmt(outcomes(rr), name))
    c = collections.Counter(x["trace"] for x in rr); print("     traces:", dict(c))
    dw = [x for x in rr if "high dwell>accept" in x["trace"]]
    if dw: print(f"     rescued by dwell: {len(dw)}, of which correct {sum(x['err']<=5 for x in dw)}")
