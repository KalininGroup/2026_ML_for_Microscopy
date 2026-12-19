"""POST HOC decomposition of the locked margin test (not part of the lock; every number here is exploratory).

Written after the locked results were seen, to ask why the registered secondary rule R2 (margin >= 0.10 and fitted
angle not at a library edge) did better than the margin alone. Reads only stats.jsonl.
  a. 2 x 2 table edge x margin for each set and condition; b. interior-only rule; c. threshold sensitivity of R1, R2;
  d. material-cluster bootstrap of the selective risk of R1, R2 and interior-only against the base rate;
  e. where wrong calls land; f. CT-QMC rows under each rule.

Usage: python posthoc.py --stats stats.jsonl --out posthoc.json
"""
import argparse, json
from collections import defaultdict
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--stats", default="stats.jsonl"); ap.add_argument("--out", default="posthoc.json")
a = ap.parse_args()
rows = [json.loads(s) for s in Path(a.stats).read_text().splitlines() if s.strip()]
SETS = {"off_library_ipt": "MUO", "in_range_off_library_ipt": "MU", "all_ipt": "LMUO", "unseen_ipt": "UO", "in_library": "L"}
RULES = {"R1": lambda r, t: r["margin"] >= t, "R2": lambda r, t: r["margin"] >= t and not r["edge"],
         "interior_only": lambda r, t: not r["edge"], "all": lambda r, t: True}
rng = np.random.default_rng(20261720)
out = {}
for cond in sorted({r["cond"] for r in rows}):
    out[cond] = {}
    for sname, groups in SETS.items():
        o = [r for r in rows if r["cond"] == cond and r["group"] in groups]
        X = dict(n=len(o), wrong=sum(r["wrong"] for r in o))
        X["edge_x_margin"] = {f"{'edge' if e else 'interior'}|{'m<0.10' if f else 'm>=0.10'}":
                              dict(n=sum(1 for r in o if r["edge"] == e and (r["margin"] < 0.10) == f),
                                   wrong=sum(r["wrong"] for r in o if r["edge"] == e and (r["margin"] < 0.10) == f))
                              for e in (False, True) for f in (False, True)}
        X["thresholds"] = {}
        for t in (0.05, 0.10, 0.15, 0.20, 0.30):
            X["thresholds"][f"{t:.2f}"] = {rn: dict(trusted=sum(1 for r in o if f(r, t)), wrong=sum(r["wrong"] for r in o if f(r, t)))
                                           for rn, f in RULES.items() if rn in ("R1", "R2")}
        by = defaultdict(list)
        for r in o:
            by[r["material"]].append(r)
        keys = sorted(by)
        X["rules"] = {}
        for rn, f in RULES.items():
            t = [r for r in o if f(r, 0.10)]
            d = []
            for _ in range(2000):
                b = [r for k in rng.integers(len(keys), size=len(keys)) for r in by[keys[k]]]
                bt = [r for r in b if f(r, 0.10)]
                if bt:
                    d.append((sum(r["wrong"] for r in bt) / len(bt), sum(r["wrong"] for r in bt) / len(bt) - sum(r["wrong"] for r in b) / len(b)))
            d = np.array(d)
            X["rules"][rn] = dict(trusted=len(t), wrong=sum(r["wrong"] for r in t), risk=(sum(r["wrong"] for r in t) / len(t)) if t else None,
                                  risk_ci95=[float(np.percentile(d[:, 0], 2.5)), float(np.percentile(d[:, 0], 97.5))],
                                  risk_minus_base=(sum(r["wrong"] for r in t) / len(t) - X["wrong"] / X["n"]) if t else None,
                                  risk_minus_base_ci95=[float(np.percentile(d[:, 1], 2.5)), float(np.percentile(d[:, 1], 97.5))],
                                  materials_with_trusted_call=len({r["material"] for r in t}),
                                  materials_with_trusted_wrong_call=sorted({r["material"] for r in t if r["wrong"]}), valid_draws=len(d))
        w = [r for r in o if r["wrong"]]
        X["wrong_calls_at"] = {f"{th:.2f}": sum(1 for r in w if abs(r["theta_hat"] - th) < 1e-9) for th in sorted({r["theta_hat"] for r in w})}
        X["all_calls_at"] = {f"{th:.2f}": sum(1 for r in o if abs(r["theta_hat"] - th) < 1e-9) for th in sorted({r["theta_hat"] for r in o})}
        out[cond][sname] = X
    q = [r for r in rows if r["cond"] == cond and r["group"] == "Q"]
    out[cond]["ct_qmc"] = {m: dict(n=sum(1 for r in q if r["material"] == m),
                                   trusted_R1=sum(1 for r in q if r["material"] == m and r["margin"] >= 0.10),
                                   trusted_R2=sum(1 for r in q if r["material"] == m and r["margin"] >= 0.10 and not r["edge"]),
                                   at_edge=sum(1 for r in q if r["material"] == m and r["edge"]),
                                   eps_hat=sorted(r["eps_hat"] for r in q if r["material"] == m))
                           for m in sorted({r["material"] for r in q})}
Path(a.out).write_text(json.dumps(out, indent=1))
for cond, C in out.items():
    for sname, X in C.items():
        if sname == "ct_qmc":
            print(cond, "CT-QMC", X); continue
        print(f"{cond:5s} {sname:26s} n {X['n']:3d} wrong {X['wrong']:3d} | " + " | ".join(
            f"{rn}: {R['wrong']}/{R['trusted']}" + (f" = {R['risk']:.3f} [{R['risk_ci95'][0]:.3f}, {R['risk_ci95'][1]:.3f}] d {R['risk_minus_base']:+.3f} [{R['risk_minus_base_ci95'][0]:+.3f}, {R['risk_minus_base_ci95'][1]:+.3f}]" if R['trusted'] else "")
            for rn, R in X["rules"].items() if rn != "all"))
        print("      edge x margin", {k: f"{v['wrong']}/{v['n']}" for k, v in X["edge_x_margin"].items()}, "| wrong at", X["wrong_calls_at"])
        print("      thresholds", {t: {rn: f"{v['wrong']}/{v['trusted']}" for rn, v in d.items()} for t, d in X["thresholds"].items()})
