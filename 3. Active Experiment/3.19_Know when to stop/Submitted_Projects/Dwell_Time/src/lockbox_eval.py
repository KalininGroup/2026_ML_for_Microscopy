"""One-time lockbox evaluation (Helios G4 PFIB). Uses frozen models; no fitting on lockbox data."""
import json, numpy as np
from policy_v2 import models_for, run
from policy_v import run_unit, index, report
from final_policy import apply, summarize
DEV = json.load(open("multi_dev.json")) + json.load(open("multi_starter.json"))
LB = json.load(open("multi_lockbox.json"))
M = models_for(DEV)          # identical to the frozen models (deterministic)
frozen = json.load(open("policy_v2_dev.json"))["models"]
assert all(abs(M[s]["tau_up"] - frozen[s]["tau_up"]) < 1e-9 and M[s]["kl"] == frozen[s]["kl"] for s in M), "model drift"
IDX = index(LB)
res = {}
res["always low"] = [apply(u, M[u["specimen"]], upgrade=False) | {"accepted": True} for u in LB]
res["always high"] = [apply(u, M[u["specimen"]], upgrade=True) | {"accepted": True} for u in LB]
res["dwell-only policy"] = [run_unit(u, M[u["specimen"]], IDX, allow_kv=False) for u in LB]
res["prior + evidence policy"] = [run(u, M[u["specimen"]], IDX) for u in LB]
res["always re-acquire at 20 kV"] = [run_unit(u, M[u["specimen"]], IDX, force_kv=True) for u in LB]
print(f"LOCKBOX: {len(LB)} acquisitions, Helios G4 PFIB, specimens {sorted({u['specimen'] for u in LB})}")
out = {}
for k, rows in res.items():
    if "raised" not in rows[0]:
        for r in rows: r["raised"] = False
    out[k] = report(rows, k)
rows = res["prior + evidence policy"]
for v in (5000, 10000, 20000):
    g = [r for r in rows if r["voltage"] == v]; a = [r for r in g if r["accepted"]]
    if g: print(f"  {v//1000:2d} kV n={len(g):2d}  accMAE {np.mean([r['err'] for r in a]):5.2f}  cov {len(a)/len(g)*100:3.0f}%  raises {sum(r['raised'] for r in g)}  upgrades {sum(r['upgraded'] for r in g)}")
lo = {r["roi"]: r for r in res["always low"]}
for v in (5000, 10000, 20000):
    g = [r for r in res["always low"] if r["inst"].endswith(f"{v//1000}kV")]
    if g: print(f"  always-low at {v//1000:2d} kV: MAE {np.mean([r['err'] for r in g]):5.2f} (n={len(g)})")
json.dump({k: v for k, v in res.items()}, open("lockbox_results.json", "w"), indent=1, default=float)
