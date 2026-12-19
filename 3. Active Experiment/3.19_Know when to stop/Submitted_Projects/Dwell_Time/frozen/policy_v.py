"""Voltage-aware three-action policy (extends final_policy.py).

Actions for a unit = (instrument, region, voltage), starting from its cheap bse_low image:
  ACCEPT   low-dwell estimate
  UPGRADE  to bse_high at the same voltage (dark-and-smooth estimate), if bracket width >= tau_up
  RAISE_KV when the cheap image shows the low-contrast signature (dark-class spread >= tau_ab)
           and the unit is below 20 kV: re-acquire bse_low at 20 kV on the same instrument and
           region, then apply ACCEPT/UPGRADE there (no further voltage change, no abstention there
           unless its own spread also exceeds tau_ab).
  ABSTAIN  if the signature appears at 20 kV, or the 20 kV acquisition is not available.
Cost unit = one low-dwell image of the unit. RAISE_KV costs 1 + OVERHEAD (re-tuning the column);
primary OVERHEAD equals the high/low dwell cost ratio of the unit (declared: changing voltage is
as expensive as one high-dwell image); sensitivity at 0 and 3x that value is reported.
All thresholds come from final_policy.fit on training specimens only.
"""
import json
import numpy as np
from final_policy import fit, width, summarize

TOL = 5.0


def index(U):
    return {(u["sem"], u["region"], u["voltage"]): u for u in U}


def run_unit(u, m, IDX, overhead_mult=1.0, allow_kv=True, force_kv=None):
    ratio = u["cost"]["bse_high"] / u["cost"]["bse_low"]
    sig = u["low"]["spread"] >= m["tau_ab"]
    trace = ["low"]
    cost = 1.0
    raise_kv = (force_kv if force_kv is not None else (sig and allow_kv)) and u["voltage"] < 20000
    target, accepted = u, True
    if raise_kv:
        t = IDX.get((u["sem"], u["region"], 20000))
        if t is None:
            accepted = False
        else:
            target = t
            cost += 1 + overhead_mult * ratio
            trace.append("raise_kV")
            if t["low"]["spread"] >= m["tau_ab"]:
                accepted = False
    elif sig:
        accepted = False
    up = width(target) >= m["tau_up"]
    if up:
        cost += target["cost"]["bse_high"] / target["cost"]["bse_low"]
        trace.append("upgrade")
    est = target["high"][m["kd"]] if up else target["low"][m["kl"]]
    trace.append("accept" if accepted else "abstain")
    return dict(roi=u["roi"], specimen=u["specimen"], region=u["region"], inst=f"{u['sem'].split()[0]} {u['voltage']//1000}kV",
                voltage=u["voltage"], upgraded=bool(up), raised=bool(raise_kv and len(trace) > 2 and trace[1] == "raise_kV"),
                accepted=accepted, est=est * 100, ref=u["ref"] * 100, err=abs(est - u["ref"]) * 100,
                cost=cost, trace=">".join(trace))


def evaluate(U, models, **kw):
    IDX = index(U)
    return [run_unit(u, models[u["specimen"]], IDX, **kw) for u in U]


def fold_models(train_units):
    specs = sorted({u["specimen"] for u in train_units})
    return {s: fit([u for u in train_units if u["specimen"] != s]) for s in specs}


def report(rows, label):
    S = summarize(rows)
    n_raise = sum(r["raised"] for r in rows)
    print(f"{label:44s} all-MAE {S['mae_all']:5.2f} | acc-MAE {S['mae_acc']:5.2f} | cov {S['coverage']*100:3.0f}% | "
          f"wrong {S['wrong']:2d} ({S['wrong_rate']*100:3.0f}%) | upgrades {S['upgrades']:2d} | raises {n_raise:2d} | cost {S['cost']:5.1f}x")
    return S


if __name__ == "__main__":
    U = json.load(open("/home/claude/kws/multi_dev.json")) + json.load(open("/home/claude/kws/multi_starter.json"))
    M = fold_models(U)
    print("Development set (103 acquisitions, specimen held out):")
    base = report(evaluate(U, M, allow_kv=False), "dwell-only policy (abstain on signature)")
    rows = evaluate(U, M)
    main = report(rows, "voltage-aware policy (overhead = 1 high image)")
    for om in (0.0, 3.0):
        report(evaluate(U, M, overhead_mult=om), f"   sensitivity: overhead = {om:g} high images")
    report(evaluate(U, M, force_kv=True), "always re-acquire at 20 kV (ignores signal)")
    # random voltage raises: same number of raises among sub-20 kV units, per specimen
    n_r = {s: sum(r["raised"] for r in rows if r["specimen"] == s) for s in M}
    IDX = index(U)
    rs = []
    for seed in range(50):
        rng = np.random.default_rng(seed)
        out = []
        for s in M:
            cand = [u for u in U if u["specimen"] == s and u["voltage"] < 20000 and (u["sem"], u["region"], 20000) in IDX]
            pick = set(u["roi"] for u in np.array(cand, dtype=object)[rng.choice(len(cand), min(n_r[s], len(cand)), replace=False)])
            for u in U:
                if u["specimen"] != s:
                    continue
                r = run_unit(u, M[s], IDX, force_kv=u["roi"] in pick)
                r["accepted"] = True  # random control does not abstain; compare all-MAE
                out.append(r)
        rs.append(summarize(out)["mae_all"])
    allm = summarize([dict(r, accepted=True) for r in rows])["mae_all"]
    print(f"random voltage raises, same count (50 seeds): all-MAE median {np.median(rs):.2f} [{np.percentile(rs,10):.2f}-{np.percentile(rs,90):.2f}]"
          f" vs policy {allm:.2f} (no abstention) -> policy better than {np.mean(np.array(rs) > allm)*100:.0f}% of seeds")
    print("\nby voltage (accepted MAE / coverage / raises):")
    for v in (5000, 10000, 20000):
        g = [r for r in rows if r["voltage"] == v]
        a = [r for r in g if r["accepted"]]
        print(f"  {v//1000:2d} kV n={len(g):2d}  accMAE {np.mean([r['err'] for r in a]):5.2f}  cov {len(a)/len(g)*100:3.0f}%  raises {sum(r['raised'] for r in g)}")
    json.dump(dict(rows=rows, models=M), open("/home/claude/kws/policy_v_dev.json", "w"), indent=1, default=float)
