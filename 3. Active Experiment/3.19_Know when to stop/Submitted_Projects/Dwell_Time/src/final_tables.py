"""Final comparison tables with explicit counts, kept separate for the official replay and the expanded benchmark.

Cost accounting (multiples of the unit's own low-dwell BSE image, i.e. dwell_low x pixels):
  low image = 1; high image = high/low dwell ratio of that unit; a voltage change adds one high-image equivalent
  (declared overhead) plus the new image. Official replay: the starter's mandatory first low image is always charged.
  Expanded benchmark: a fixed high-dwell protocol pays only for the high image it acquires.
Estimators: round-2 (bracket-corrected); round-1 dark-and-smooth (H0) shown as the strongest earlier high-dwell estimator.
"""
import json, numpy as np, csv
from v3lib import *
import controller as C
U = dev_units(); IDX = C.index(U)
OUT = []

def row(pop, pol, rows):
    o = outcomes(rows)
    specs = sorted({r["specimen"] for r in rows})
    per = "; ".join(f"{s}: {sum(r['accepted'] and r['err']<=5 for r in rows if r['specimen']==s)}c/{sum(r['accepted'] and r['err']>5 for r in rows if r['specimen']==s)}w/{sum(not r['accepted'] for r in rows if r['specimen']==s)}a" for s in specs)
    n_acc = o["correct_accept"] + o["wrong_accept"]
    OUT.append(dict(population=pop, policy=pol, n=o["n"], correct=o["correct_accept"], wrong=o["wrong_accept"], accepted=n_acc,
                    justified_abstain=o["justified_abstain"], unnecessary_abstain=o["unnecessary_abstain"],
                    wrong_per_accepted=f"{o['wrong_accept']}/{n_acc}", wrong_per_all=f"{o['wrong_accept']}/{o['n']}",
                    mae_full=round(o["mae_all"], 2), mae_accepted=round(o["mae_acc"], 2) if n_acc else "n/a",
                    worst_specimen_mae=round(o["worst_spec_mae"], 2), mean_cost_x=round(o["cost"], 1), per_specimen=per))

def R(u, est, acc, cost):
    return dict(err=abs(est - u["ref"]) * 100, accepted=bool(acc), specimen=u["specimen"], cost=cost)

# ---------------- official 10 kV replay (specimen held out; actions: low, high, accept, abstain)
pols = {k: [] for k in ["round-2 cheap, accept all", "round-2 cheap + gate", "round-2 cheap + gate, dwell if rejected",
                        "round-1 dark-and-smooth high dwell, accept all", "round-2 high dwell (H1), accept all"]}
for tr, te in folds_specimen(U, lambda u: u["inst"] == "Helios" and u["voltage"] == 10000):
    E, m = fit_estimators(tr)
    for u in te:
        e = E["low_E1v"](u)
        pols["round-2 cheap, accept all"].append(R(u, e, True, 1))
        pols["round-2 cheap + gate"].append(R(u, e, C.accept(u, "low", m["sigma_low"], e), 1))
        r = C.control(u, E, m, IDX, allow_kv=False); pols["round-2 cheap + gate, dwell if rejected"].append(R(u, r["est"], r["accepted"], r["cost"]))
        pols["round-1 dark-and-smooth high dwell, accept all"].append(R(u, E["high_H0"](u), True, 1 + u["ratio"]))
        pols["round-2 high dwell (H1), accept all"].append(R(u, E["high_H1"](u), True, 1 + u["ratio"]))
for k, v in pols.items(): row("official 10 kV replay (12 units)", k, v)

# ---------------- expanded benchmark: development, doubly held out, initial voltage selectable -> 20 kV units, unique
pols = {k: [] for k in ["fixed 20 kV cheap, accept all", "fixed 20 kV high dwell (H1), accept all", "fixed 20 kV high dwell (H0), accept all",
                        "fixed 20 kV cheap + gate", "fixed 20 kV cheap + gate, dwell if rejected"]}
for tr, te in folds_double(U):
    E, m = fit_estimators(tr)
    for u in te:
        if u["voltage"] != 20000: continue
        e = E["low_E1v"](u)
        pols["fixed 20 kV cheap, accept all"].append(R(u, e, True, 1))
        pols["fixed 20 kV high dwell (H1), accept all"].append(R(u, E["high_H1"](u), True, u["ratio"]))
        pols["fixed 20 kV high dwell (H0), accept all"].append(R(u, E["high_H0"](u), True, u["ratio"]))
        pols["fixed 20 kV cheap + gate"].append(R(u, e, C.accept(u, "low", m["sigma_low"], e), 1))
        r = C.control(u, E, m, IDX, allow_kv=False); pols["fixed 20 kV cheap + gate, dwell if rejected"].append(R(u, r["est"], r["accepted"], r["cost"]))
for k, v in pols.items(): row("expanded: start at 20 kV, development, doubly held out (34 units)", k, v)

# ---------------- expanded benchmark: initial voltage as acquired (all 103 development units)
pols = {k: [] for k in ["as acquired, cheap, accept all", "as acquired, cheap + gate", "sequential controller (gate, 20 kV, dwell, abstain)"]}
for tr, te in folds_double(U):
    E, m = fit_estimators(tr)
    for u in te:
        e = E["low_E1v"](u)
        pols["as acquired, cheap, accept all"].append(R(u, e, True, 1))
        pols["as acquired, cheap + gate"].append(R(u, e, C.accept(u, "low", m["sigma_low"], e), 1))
        r = C.control(u, E, m, IDX); pols["sequential controller (gate, 20 kV, dwell, abstain)"].append(R(u, r["est"], r["accepted"], r["cost"]))
for k, v in pols.items(): row("expanded: start voltage as acquired, development, doubly held out (103 units)", k, v)

# ---------------- post-lockbox (descriptive; instrument inspected after round 1)
LB = load("lockbox"); IL = C.index(LB)
pols = {k: [] for k in ["cheap, accept all", "cheap + gate", "sequential controller", "round-1 dark-and-smooth high dwell, accept all (as acquired)"]}
for s in sorted({u["specimen"] for u in LB}):
    E, m = fit_estimators([u for u in U if u["specimen"] != s])
    for u in [x for x in LB if x["specimen"] == s]:
        e = E["low_E1v"](u)
        pols["cheap, accept all"].append(R(u, e, True, 1)); pols["cheap + gate"].append(R(u, e, C.accept(u, "low", m["sigma_low"], e), 1))
        r = C.control(u, E, m, IL); pols["sequential controller"].append(R(u, r["est"], r["accepted"], r["cost"]))
        pols["round-1 dark-and-smooth high dwell, accept all (as acquired)"].append(R(u, E["high_H0"](u), True, u["ratio"]))
for k, v in pols.items(): row("post-lockbox, Helios G4 PFIB (33 units)", k, v)

with open("final_tables.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(OUT[0])); w.writeheader(); w.writerows(OUT)
cur = None
for o in OUT:
    if o["population"] != cur:
        cur = o["population"]; print(f"\n== {cur}")
    print(f"  {o['policy']:58s} correct {o['correct']:3d} | wrong {o['wrong_per_accepted']:>6s} of accepted | abstain just/unnec {o['justified_abstain']}/{o['unnecessary_abstain']} "
          f"| MAE full {o['mae_full']:5.2f} acc {str(o['mae_accepted']):>5s} | worst spec {o['worst_specimen_mae']:5.2f} | cost {o['mean_cost_x']:5.1f}x")
