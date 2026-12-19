"""Official 10 kV replay (Helios NanoLab, 12 regions), specimen held out; training uses all units of the other two
specimens (any instrument). Actions available in the replay: cheap image, high dwell, accept, abstain.
Also: post-lockbox evaluation on Helios G4 PFIB (models fitted on development units of the other specimens)."""
import numpy as np, json, collections
from v3lib import *
from controller import control, index
U = dev_units(); LB = load("lockbox")
def run(test_units, IDX, label_set):
    res = collections.defaultdict(list)
    for s in sorted({u["specimen"] for u in test_units}):
        tr = [u for u in U if u["specimen"] != s]
        E, m = fit_estimators(tr)
        for u in [x for x in test_units if x["specimen"] == s]:
            cands = {
              "cheap image (E1v), accept all": dict(est=E["low_E1v"](u), cost=1, accepted=True, trace=["low"]),
              "high dwell (H1), accept all": dict(est=E["high_H1"](u), cost=1+u["ratio"], accepted=True, trace=["high"]),
              "high dwell (H0 dark&smooth), accept all": dict(est=E["high_H0"](u), cost=1+u["ratio"], accepted=True, trace=["high"]),
              "controller: accept/abstain": control(u, E, m, IDX, allow_kv=False, allow_dwell=False),
              "controller: + dwell": control(u, E, m, IDX, allow_kv=False),
            }
            if label_set == "lockbox":
                cands["controller: + voltage + dwell"] = control(u, E, m, IDX)
                cands["controller: START 20 kV, no dwell"] = control(u, E, m, IDX, start20=True, allow_dwell=False)
            for k, r in cands.items():
                if r is None: continue
                res[k].append(dict(err=abs(r["est"]-u["ref"])*100, accepted=r["accepted"], specimen=u["specimen"], cost=r["cost"],
                                   trace=">".join(r["trace"]), roi=u["roi"], est=r["est"]*100, ref=u["ref"]*100, kV=u["voltage"]//1000))
    return res
ST = [u for u in U if u["inst"] == "Helios" and u["voltage"] == 10000]
off = run(ST, index(ST), "official")
print("== OFFICIAL 10 kV REPLAY (12 regions)  [starter best: training mean 14.26 pp, all accepted]")
for k, rows in off.items(): print(fmt(outcomes(rows), k))
print("\n   per-region trace, controller + dwell:")
for r in off["controller: + dwell"]: print(f"     {r['roi']:30s} {r['trace']:28s} est {r['est']:5.1f} ref {r['ref']:5.1f} err {r['err']:5.1f}")
lb = run(LB, index(LB), "lockbox")
print("\n== POST-LOCKBOX (Helios G4 PFIB, 33 acquisitions; already inspected once, so not a clean test)")
for k, rows in lb.items(): print(fmt(outcomes(rows), k))
json.dump(dict(official=off, lockbox=lb), open("ctrl_official.json", "w"), indent=1)
