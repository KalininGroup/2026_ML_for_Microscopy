"""Audit P0: three predeclared gate rules (auditor's list), same estimator splits, fixed tolerance and plausibility.
  G0 control:   estimate f2 - beta*w,  accept if w <= 2*TOL
  G1 radius:    estimate f2 - beta*w,  accept if r = max(|est-L|,|est-U|) <= TOL
  G2 midpoint:  estimate (L+U)/2,       accept if U-L <= 2*TOL
All: plausibility 10-70%. Also reports bracket coverage (ref in [L,U]) and checks f2<f3 / beta range."""
import numpy as np, collections, math, json
from v3lib import *
import controller as C
U = dev_units(); IDX = C.index(U)
def rule_eval(u, E, m, beta_v):
    s = m["sigma_low"]; a, b = f2(u, "low", s), f3(u, "low", s); L, H = min(a, b), max(a, b)
    e0 = E["low_E1v"](u); mid = (L + H) / 2
    r = max(abs(e0 - L), abs(e0 - H))
    pl = lambda x: C.LO <= x <= C.HI
    return dict(G0=(e0, (H - L) <= 2 * TOL / 100 and pl(e0)), G1=(e0, r <= TOL / 100 and pl(e0)), G2=(mid, (H - L) <= 2 * TOL / 100 and pl(mid)),
                inside=L <= u["ref"] <= H, f2_lt_f3=a < b)
def run(pairs, label):
    res = collections.defaultdict(list); flags = collections.Counter(); betas = []
    for tr, te in pairs:
        E, m = fit_estimators(tr); betas += list(m["beta_low_v"].values())
        for u in te:
            o = rule_eval(u, E, m, m["beta_low_v"]); flags["f2<f3"] += o["f2_lt_f3"]; flags["ref inside bracket"] += o["inside"]; flags["n"] += 1
            for g in ("G0", "G1", "G2"):
                est, acc = o[g]
                res[g].append(dict(err=abs(est - u["ref"]) * 100, accepted=acc, specimen=u["specimen"], inst=u["inst"], kV=u["voltage"] // 1000,
                                   cost=1, inside=o["inside"], region=u["region"]))
    print(f"\n== {label}  | n={flags['n']} | f2<f3 cases: {flags['f2<f3']} | reference inside [L,U]: {flags['ref inside bracket']}/{flags['n']} "
          f"| beta range {min(betas):.2f}-{max(betas):.2f} (clipped to [0,1])")
    for g, rows in res.items():
        o = outcomes(rows); wa = [r for r in rows if r["accepted"] and r["err"] > TOL]
        print(fmt(o, g) + f" | wrong accepts with ref outside bracket: {sum(not r['inside'] for r in wa)}/{len(wa)}")
    return res
U20 = [u for u in U if u["voltage"] == 20000]
ST = lambda u: u["inst"] == "Helios" and u["voltage"] == 10000
r_off = run([(tr, [u for u in te if ST(u)]) for tr, te in folds_specimen(U)], "OFFICIAL 10 kV replay (cheap image)")
r20 = run([(tr, [u for u in te if u["voltage"] == 20000]) for tr, te in folds_double(U)], "DEV 20 kV, unique units, doubly held-out")
rall = run(folds_double(U), "DEV all voltages at own voltage, doubly held-out")
for v in (5, 10, 20):
    for g in ("G0", "G1", "G2"):
        o = outcomes([r for r in rall[g] if r["kV"] == v]); print(f"   {v:2d} kV {g}: correct {o['correct_accept']}/{o['n']} wrong {o['wrong_accept']} cov {o['coverage']*100:.0f}% accMAE {o['mae_acc']:.2f}")
print("\nDEV 20 kV G0 by specimen and instrument (correct/wrong/abstain):")
for key in ("specimen", "inst"):
    for k in sorted({r[key] for r in r20["G0"]}):
        g = [r for r in r20["G0"] if r[key] == k]
        print(f"   {k:12s} correct {sum(r['accepted'] and r['err']<=5 for r in g)} wrong {sum(r['accepted'] and r['err']>5 for r in g)} abstain {sum(not r['accepted'] for r in g)} (n={len(g)})")
wr = [r for r in r20["G0"] if r["accepted"] and r["err"] > 5]; print("   wrong stop(s):", [(r["region"], r["inst"], round(r["err"], 1)) for r in wr])
def hyp(N, K, n):
    return (math.comb(K, 0) * math.comb(N - K, n) + math.comb(K, 1) * math.comb(N - K, n - 1)) / math.comb(N, n)
print(f"\nexact P(<=1 wrong | random subset): official N=12,K=4,n=7: {hyp(12,4,7):.4f}; dev20 N=34,K=8,n=20: {hyp(34,8,20):.5f}")
json.dump({"official": r_off, "dev20": r20, "devall": rall}, open("gates.json", "w"))
