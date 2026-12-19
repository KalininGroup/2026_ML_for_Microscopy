import numpy as np, json
from v3lib import *
from controller import control, index
U = dev_units(); IDX = index(U)
POL = {
 "fixed: cheap image as acquired":        lambda u,E,m: dict(est=E["low_E1v"](u), cost=1, accepted=True, trace=["low"]),
 "fixed: high dwell as acquired":         lambda u,E,m: dict(est=E["high_H1"](u), cost=1+u["ratio"], accepted=True, trace=["high"]),
 "fixed: START at 20 kV, cheap image":    lambda u,E,m: (lambda t: None if t is None else dict(est=E["low_E1v"](t), cost=1, accepted=True, trace=["low@20"]))(IDX.get((u["inst"],u["region"],20000))),
 "fixed: START at 20 kV, high dwell":     lambda u,E,m: (lambda t: None if t is None else dict(est=E["high_H1"](t), cost=1+t["ratio"], accepted=True, trace=["high@20"]))(IDX.get((u["inst"],u["region"],20000))),
 "controller: accept/abstain only":       lambda u,E,m: control(u,E,m,IDX,allow_kv=False,allow_dwell=False),
 "controller: + dwell":                   lambda u,E,m: control(u,E,m,IDX,allow_kv=False),
 "controller: + voltage + dwell":         lambda u,E,m: control(u,E,m,IDX),
 "controller: START at 20 kV (+ dwell)":  lambda u,E,m: control(u,E,m,IDX,start20=True),
}
def evaluate(F, start_filter=lambda u: True):
    res = {k: [] for k in POL}
    for tr, te in F:
        E, m = fit_estimators(tr)
        for u in te:
            if not start_filter(u): continue
            for k, f in POL.items():
                r = f(u, E, m)
                if r is None: continue
                ref = u["ref"]
                res[k].append(dict(err=abs(r["est"]-ref)*100, accepted=r["accepted"], specimen=u["specimen"], cost=r["cost"],
                                   trace=">".join(r["trace"]), roi=u["roi"], kV=u["voltage"]//1000, inst=u["inst"]))
    return res
if __name__ == "__main__":
    F = folds_double(U)
    res = evaluate(F)
    print("== DEVELOPMENT, doubly held-out (specimen x instrument), all starting voltages")
    for k, rows in res.items(): print(fmt(outcomes(rows), k))
    for v in (5, 10):
        print(f"\n== subset: acquisitions that START at {v} kV")
        for k in ["fixed: cheap image as acquired", "fixed: START at 20 kV, cheap image", "controller: + dwell", "controller: + voltage + dwell"]:
            print(fmt(outcomes([r for r in res[k] if r["kV"] == v]), k))
    json.dump({k: v for k, v in res.items()}, open("ctrl_dev.json", "w"))
