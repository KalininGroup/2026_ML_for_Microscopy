"""FROZEN POLICY (declared before opening the lockbox).

Per acquisition unit (one region on one instrument at one voltage):
  1. Acquire bse_low. Measure 2-class fraction at blur sigma_low (chosen on training specimens).
     Compute bracket width w = f2(0.45 um) - f3(0.45 um) and dark-class spread (0.45 um).
  2. UPGRADE if w >= tau_up: acquire bse_high, report dark-and-smooth estimate (config chosen
     on training). tau_up minimises training [MAE + LAMBDA * mean(upgraded)], LAMBDA = 2 pp.
  3. ABSTAIN if spread >= tau_ab, tau_ab = 80th percentile of training spread (target ~80% coverage).
  4. Otherwise ACCEPT.
Training uses only specimens other than the held-out one. Costs: dwell-based proxy, low + high
when upgraded, normalised to cost of one low image on that unit.
Controls: always low, always high (dark&smooth), random upgrades with the same count per fold
(50 seeds), random abstention at the same coverage (200 draws), oracle orderings (ceilings).
"""
import json
import sys
import numpy as np

LAMBDA = 2.0
Q_AB = 80
SIG = ["G0.3", "G0.45", "G0.65", "G1.0"]
DSK = ["ds_0.3_0.6", "ds_0.6_1.0"]


def width(u):
    return (u["low"]["G0.45"] - u["low"]["T3_0.45"]) * 100


def fit(train):
    kl = min(SIG, key=lambda k: np.mean([abs(u["low"][k] - u["ref"]) for u in train]))
    kd = min(DSK, key=lambda k: np.mean([abs(u["high"][k] - u["ref"]) for u in train]))
    el = {u["roi"]: abs(u["low"][kl] - u["ref"]) * 100 for u in train}
    eh = {u["roi"]: abs(u["high"][kd] - u["ref"]) * 100 for u in train}
    cands = sorted({width(u) for u in train}) + [np.inf]

    def obj(t):
        up = [width(u) >= t for u in train]
        return np.mean([eh[u["roi"]] if f else el[u["roi"]] for u, f in zip(train, up)]) + LAMBDA * np.mean(up)

    tau_up = min(cands, key=lambda t: (obj(t), -t if np.isfinite(t) else -1e9))
    tau_ab = float(np.percentile([u["low"]["spread"] for u in train], Q_AB))
    return dict(kl=kl, kd=kd, tau_up=tau_up, tau_ab=tau_ab)


def apply(u, m, upgrade=None):
    up = width(u) >= m["tau_up"] if upgrade is None else upgrade
    est = u["high"][m["kd"]] if up else u["low"][m["kl"]]
    ab = u["low"]["spread"] >= m["tau_ab"]
    cost = 1 + (u["cost"]["bse_high"] / u["cost"]["bse_low"] if up else 0)
    return dict(roi=u["roi"], specimen=u["specimen"], region=u["region"], inst=f"{u['sem'].split()[0]} {u['voltage']//1000}kV",
                upgraded=bool(up), accepted=not ab, est=est * 100, ref=u["ref"] * 100,
                err=abs(est - u["ref"]) * 100, cost=cost, width=width(u), spread=u["low"]["spread"])


def summarize(rows, tol=5.0):
    specs = sorted({r["specimen"] for r in rows})
    mac = lambda f, sel=lambda r: True: float(np.mean([np.mean([f(r) for r in rows if r["specimen"] == s and sel(r)])
                                                        for s in specs if any(sel(r) for r in rows if r["specimen"] == s)]))
    acc = lambda r: r["accepted"]
    return dict(mae_all=mac(lambda r: r["err"]), mae_acc=mac(lambda r: r["err"], acc), cost=mac(lambda r: r["cost"]),
                coverage=np.mean([r["accepted"] for r in rows]), upgrades=int(sum(r["upgraded"] for r in rows)),
                wrong=int(sum(r["accepted"] and r["err"] > tol for r in rows)),
                wrong_rate=float(np.mean([r["err"] > tol for r in rows if r["accepted"]])))


def crossval(U, models=None):
    out, ms = [], {}
    for s in sorted({u["specimen"] for u in U}):
        m = fit([u for u in U if u["specimen"] != s]) if models is None else models
        ms[s] = m
        out += [apply(u, m) for u in U if u["specimen"] == s]
    return out, ms


if __name__ == "__main__":
    U = json.load(open("/home/claude/kws/multi_dev.json")) + json.load(open("/home/claude/kws/multi_starter.json"))
    rows, ms = crossval(U)
    S = summarize(rows)
    print("fold models:", {s: {k: (round(v, 3) if isinstance(v, float) else v) for k, v in m.items()} for s, m in ms.items()})
    print(f"FROZEN POLICY  all-MAE {S['mae_all']:.2f} | accepted MAE {S['mae_acc']:.2f} | coverage {S['coverage']*100:.0f}% | "
          f"upgrades {S['upgrades']}/{len(rows)} | cost {S['cost']:.1f}x | wrong stops {S['wrong']} ({S['wrong_rate']*100:.0f}% of accepted)")
    # controls
    def ctrl(flag):
        rr = []
        for s in sorted({u["specimen"] for u in U}):
            m = ms[s]
            rr += [apply(u, m, upgrade=flag(u)) for u in U if u["specimen"] == s]
        return rr
    for name, f in [("always low", lambda u: False), ("always high", lambda u: True)]:
        c = summarize(ctrl(f))
        print(f"{name:12s}   all-MAE {c['mae_all']:.2f} | accepted MAE {c['mae_acc']:.2f} | cost {c['cost']:.1f}x")
    # random upgrades, same count per specimen
    n_up = {s: sum(r["upgraded"] for r in rows if r["specimen"] == s) for s in ms}
    rnd = []
    for seed in range(50):
        rng = np.random.default_rng(seed)
        rr = []
        for s in ms:
            us = [u for u in U if u["specimen"] == s]
            pick = set(np.array([u["roi"] for u in us])[rng.choice(len(us), n_up[s], replace=False)])
            rr += [apply(u, ms[s], upgrade=u["roi"] in pick) for u in us]
        rnd.append(summarize(rr)["mae_all"])
    print(f"random upgrades (same count, 50 seeds): all-MAE median {np.median(rnd):.2f} [{np.percentile(rnd,10):.2f}-{np.percentile(rnd,90):.2f}]"
          f" -> policy better than {np.mean(np.array(rnd) > S['mae_all'])*100:.0f}% of seeds")
    # random abstention at same coverage (keeping the policy's upgrade decisions)
    rng = np.random.default_rng(1)
    ra = []
    for _ in range(200):
        rr = [dict(r) for r in rows]
        for s in ms:
            idx = [i for i, r in enumerate(rr) if r["specimen"] == s]
            k = sum(rows[i]["accepted"] for i in idx)
            keep = set(rng.choice(idx, k, replace=False))
            for i in idx:
                rr[i]["accepted"] = i in keep
        ra.append(summarize(rr)["mae_acc"])
    print(f"random abstention (same coverage, 200 draws): accepted MAE median {np.median(ra):.2f} [{np.percentile(ra,10):.2f}-{np.percentile(ra,90):.2f}]"
          f" -> policy better than {np.mean(np.array(ra) > S['mae_acc'])*100:.0f}% of draws")
    print("\nby instrument (accepted MAE / coverage / upgrades)")
    for i in sorted({r["inst"] for r in rows}):
        g = [r for r in rows if r["inst"] == i]
        a = [r for r in g if r["accepted"]]
        print(f"  {i:12s} n={len(g):2d}  accMAE {np.mean([r['err'] for r in a]) if a else float('nan'):5.2f}  cov {len(a)/len(g)*100:3.0f}%  up {sum(r['upgraded'] for r in g)}")
    json.dump(dict(rows=rows, models={s: m for s, m in ms.items()}, summary=S, random_up=rnd, random_ab=ra),
              open("/home/claude/kws/final_dev.json", "w"), indent=1, default=float)
