"""Specimen-held-out evaluation of measurement methods and acquisition policies.

Rules followed (from docs/evaluation.md): every parameter, threshold and estimator
choice is made using only the two training specimens; the held-out specimen's
reference fractions are touched only when scoring. Cost per ROI is the sum of
dwell_s * 1e6 * pixels over distinct views requested. Metrics are averaged over
ROIs within a specimen, then macro-averaged over the three specimens.
"""
import json
import itertools
import numpy as np

D = json.load(open("/home/claude/kws/features.json"))
REG = D["regions"]
REF = D["ref"]
COST = D["cost"]
F = D["feat"]
SPECS = sorted({r["specimen"] for r in REG})
ROIS = [r["roi"] for r in REG]
SPEC = {r["roi"]: r["specimen"] for r in REG}
SIG = ["I2", "I4", "I8", "I16", "I24"]
TEX = [k for k in F[ROIS[0]]["bse_high"] if k.startswith("T")]
TOL = 0.05


def macro(per_roi, rois):
    """per_roi: dict roi->value. Mean within specimen, then over specimens."""
    vals = [np.mean([per_roi[r] for r in rois if SPEC[r] == s]) for s in SPECS if any(SPEC[r] == s for r in rois)]
    return float(np.mean(vals))


def tmae(train, view, key):
    return np.mean([abs(F[r][view][key] - REF[r]) for r in train])


# ---------------------------------------------------------------- estimators
def pick(train, view, keys):
    return min(keys, key=lambda k: tmae(train, view, k))


def final_upgraded(train, kI, kT):
    """Estimator used once bse_high is in hand; chosen on training ROIs."""
    cands = {
        "I_high": lambda r: F[r]["bse_high"][kI],
        "T_high": lambda r: F[r]["bse_high"][kT],
        "mean_IT": lambda r: 0.5 * (F[r]["bse_high"][kI] + F[r]["bse_high"][kT]),
    }
    name = min(cands, key=lambda n: np.mean([abs(cands[n](r) - REF[r]) for r in train]))
    return name, cands[name]


# ---------------------------------------------------------------- one fold
def fold(test_spec, tau=None, abstain_delta=None):
    train = [r for r in ROIS if SPEC[r] != test_spec]
    test = [r for r in ROIS if SPEC[r] == test_spec]
    kI = pick(train, "bse_low", SIG)
    kT = pick(train, "bse_high", TEX)
    fname, fup = final_upgraded(train, kI, kT)

    # Choose the rim threshold on training ROIs: minimise training MAE of the policy.
    def policy_err(rois, t):
        e = []
        for r in rois:
            up = F[r]["bse_low"]["thin"] >= t
            est = fup(r) if up else F[r]["bse_low"][kI]
            e.append(abs(est - REF[r]))
        return np.mean(e)

    if tau is None:
        grid = sorted({F[r]["bse_low"]["thin"] for r in train}) + [1.01]
        tau = min(grid, key=lambda t: (policy_err(train, t), -t))  # tie -> cheaper (higher) threshold

    rows = []
    for r in test:
        low = COST[r]["bse_low"]
        up = F[r]["bse_low"]["thin"] >= tau
        est = fup(r) if up else F[r]["bse_low"][kI]
        cost = low + (COST[r]["bse_high"] if up else 0.0)
        accepted = True
        if abstain_delta is not None and up:
            accepted = abs(F[r]["bse_high"][kI] - F[r]["bse_high"][kT]) <= abstain_delta
        rows.append(dict(roi=r, spec=test_spec, upgraded=up, est=est, ref=REF[r], err=abs(est - REF[r]),
                         cost=cost, accepted=accepted, kI=kI, kT=kT, final=fname, tau=tau,
                         thin=F[r]["bse_low"]["thin"], est_low=F[r]["bse_low"][kI]))
    return rows


def run_policy(**kw):
    return [row for s in SPECS for row in fold(s, **kw)]


def summarize(rows, label):
    err = {r["roi"]: r["err"] * 100 for r in rows}
    cost = {r["roi"]: r["cost"] for r in rows}
    acc = [r for r in rows if r["accepted"]]
    cov = len(acc) / len(rows)
    wrong = sum(1 for r in acc if r["err"] > TOL)
    cmae = macro({r["roi"]: r["err"] * 100 for r in acc}, [r["roi"] for r in acc]) if acc else float("nan")
    return dict(policy=label, mae_pp=macro(err, list(err)), cost=macro(cost, list(cost)),
                upgrades=sum(r["upgraded"] for r in rows), coverage=cov, cond_mae_pp=cmae,
                wrong_stops=wrong, within_tol=sum(1 for r in rows if r["err"] <= TOL))


# ---------------------------------------------------------------- controls
def controls():
    out = []
    # training mean
    rows = []
    for s in SPECS:
        train = [r for r in ROIS if SPEC[r] != s]
        m = np.mean([REF[r] for r in train])
        rows += [dict(roi=r, err=abs(m - REF[r]), cost=COST[r]["bse_low"], accepted=True, upgraded=False)
                 for r in ROIS if SPEC[r] == s]
    out.append(summarize(rows, "training mean"))
    # always low with tuned intensity
    rows = []
    for s in SPECS:
        train = [r for r in ROIS if SPEC[r] != s]
        k = pick(train, "bse_low", SIG)
        rows += [dict(roi=r, err=abs(F[r]["bse_low"][k] - REF[r]), cost=COST[r]["bse_low"], accepted=True,
                      upgraded=False) for r in ROIS if SPEC[r] == s]
    out.append(summarize(rows, "always low (blurred intensity)"))
    # always high, best estimator chosen on training
    rows = []
    for s in SPECS:
        train = [r for r in ROIS if SPEC[r] != s]
        kI, kT = pick(train, "bse_low", SIG), pick(train, "bse_high", TEX)
        _, fup = final_upgraded(train, kI, kT)
        rows += [dict(roi=r, err=abs(fup(r) - REF[r]), cost=COST[r]["bse_low"] + COST[r]["bse_high"],
                      accepted=True, upgraded=True) for r in ROIS if SPEC[r] == s]
    out.append(summarize(rows, "always high (estimator chosen on train)"))
    return out


def random_matched(policy_rows, seeds=range(20)):
    """Same number of upgrades per held-out specimen, random ROIs, same estimators."""
    res = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        rows = []
        for s in SPECS:
            fr = [r for r in policy_rows if r["spec"] == s]
            n_up = sum(r["upgraded"] for r in fr)
            pick_up = set(rng.choice([r["roi"] for r in fr], n_up, replace=False)) if n_up else set()
            train = [r for r in ROIS if SPEC[r] != s]
            kI, kT = fr[0]["kI"], fr[0]["kT"]
            _, fup = final_upgraded(train, kI, kT)
            for r in fr:
                up = r["roi"] in pick_up
                est = fup(r["roi"]) if up else F[r["roi"]]["bse_low"][kI]
                rows.append(dict(roi=r["roi"], err=abs(est - REF[r["roi"]]), accepted=True, upgraded=up,
                                 cost=COST[r["roi"]]["bse_low"] + (COST[r["roi"]]["bse_high"] if up else 0)))
        res.append(summarize(rows, f"random seed {seed}"))
    return res


if __name__ == "__main__":
    import sys
    pol = run_policy()
    print("\nPER-ROI DECISIONS (physics gate, tau chosen on training specimens)")
    for r in pol:
        print(f"{r['roi']:30s} thin={r['thin']:.2f} tau={r['tau']:.2f} "
              f"{'UPGRADE' if r['upgraded'] else 'accept '} est={100*r['est']:5.1f} ref={100*r['ref']:5.1f} "
              f"err={100*r['err']:5.1f}  [{r['kI']},{r['kT']},{r['final']}]")
    table = controls() + [summarize(pol, "physics gate (sequential)")]
    rnd = random_matched(pol)
    maes = [x["mae_pp"] for x in rnd]
    print("\nSUMMARY (macro over specimens)")
    for t in table:
        print(f"{t['policy']:42s} MAE={t['mae_pp']:6.2f} pp  cost={t['cost']/1e6:6.2f} M  upgrades={t['upgrades']:2d}  "
              f"within5pp={t['within_tol']}/12")
    print(f"{'random, matched upgrades, 20 seeds':42s} MAE median={np.median(maes):.2f}  "
          f"range {min(maes):.2f}-{max(maes):.2f}; gate beats {np.mean([m > table[-1]['mae_pp'] for m in maes])*100:.0f}% of seeds")
    json.dump(dict(policy=pol, table=table, random=rnd), open("/home/claude/kws/results.json", "w"), indent=1, default=float)
