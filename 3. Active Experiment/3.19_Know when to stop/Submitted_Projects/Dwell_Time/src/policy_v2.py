"""Prior + evidence policy (final candidate).

PRIOR (acquisition settings): from training specimens only, compute the macro MAE of the cheap
low-dwell estimate at each voltage. If it exceeds the declared tolerance (5 pp) and the unit is
below 20 kV, RAISE_KV before trusting anything.
EVIDENCE (image): within the chosen voltage, upgrade dwell if bracket width >= tau_up; abstain if
dark-class spread >= tau_ab (both from final_policy.fit). A cheap-image signature below 20 kV
also triggers RAISE_KV even if the prior did not.
"""
import json, numpy as np
from final_policy import fit as fit_base, summarize
from policy_v import run_unit, index, report

TOL = 5.0

def fit(train):
    m = fit_base(train)
    specs = sorted({u["specimen"] for u in train})
    prior = {}
    for v in (5000, 10000, 20000):
        per = [np.mean([abs(u["low"][m["kl"]] - u["ref"]) * 100 for u in train if u["specimen"] == s and u["voltage"] == v])
               for s in specs if any(u["specimen"] == s and u["voltage"] == v for u in train)]
        prior[v] = float(np.mean(per))
    m["prior_mae"] = prior
    return m

def run(u, m, IDX, overhead_mult=1.0):
    risky = m["prior_mae"][u["voltage"]] > TOL and u["voltage"] < 20000
    sig = u["low"]["spread"] >= m["tau_ab"] and u["voltage"] < 20000
    return run_unit(u, m, IDX, overhead_mult=overhead_mult, force_kv=bool(risky or sig))

def models_for(U):
    specs = sorted({u["specimen"] for u in U})
    return {s: fit([u for u in U if u["specimen"] != s]) for s in specs}

if __name__ == "__main__":
    U = json.load(open("multi_dev.json")) + json.load(open("multi_starter.json"))
    M = models_for(U); IDX = index(U)
    print("training-specimen prior MAE by voltage, per held-out fold:")
    for s, m in M.items(): print("  ", s, {k // 1000: round(v, 1) for k, v in m["prior_mae"].items()})
    rows = [run(u, M[u["specimen"]], IDX) for u in U]
    report(rows, "prior + evidence policy")
    for om in (0.0, 3.0):
        report([run(u, M[u["specimen"]], IDX, om) for u in U], f"   sensitivity: overhead = {om:g} high images")
    from policy_v import evaluate
    report(evaluate(U, M, force_kv=True), "always re-acquire at 20 kV")
    for v in (5000, 10000, 20000):
        g = [r for r in rows if r["voltage"] == v]; a = [r for r in g if r["accepted"]]
        print(f"  {v//1000:2d} kV n={len(g):2d}  accMAE {np.mean([r['err'] for r in a]):5.2f}  cov {len(a)/len(g)*100:3.0f}%  raises {sum(r['raised'] for r in g)}  upgrades {sum(r['upgraded'] for r in g)}")
    json.dump(dict(rows=rows, models=M), open("policy_v2_dev.json", "w"), indent=1, default=float)
