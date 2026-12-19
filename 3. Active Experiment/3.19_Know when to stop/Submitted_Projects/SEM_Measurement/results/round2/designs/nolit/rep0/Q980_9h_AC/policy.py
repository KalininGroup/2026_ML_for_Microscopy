
STD_MAX = 0.02     # max ensemble std of the bse_high fraction to accept
AGREE_PP = 0.05    # max |bse_high - se_high| fraction difference for the cross-check
LAM = 0.1

def _rule_outcome(e, crosscheck):
    """Utility of the policy rule on one training episode (with or without se_high cross-check)."""
    v = e["views"]; h = v["bse_high"]; cost = h["cost_units"]
    if h["fraction_std"] > STD_MAX:
        return 0.0 - LAM * cost
    f = h["fraction"]
    if crosscheck:
        if "se_high" not in v:
            return 0.0 - LAM * cost
        s = v["se_high"]; cost += s["cost_units"]
        if abs(f - s["fraction"]) > AGREE_PP:
            return 0.0 - LAM * cost
    ok = abs(f - e["reference_fraction"]) <= 0.05
    return (1.0 if ok else -2.0) - LAM * cost

def fit(train_episodes):
    # Per microscope: does the se_high cross-check pay for itself on training data?
    by_sem = {}
    for e in train_episodes:
        if "bse_high" not in e["views"]:
            continue
        d = by_sem.setdefault(e["sem"], [0.0, 0.0, 0])
        d[0] += _rule_outcome(e, False); d[1] += _rule_outcome(e, True); d[2] += 1
    # Cross-check is the default (also for any unseen microscope); it is dropped only
    # where training utility without it is strictly higher.
    crosscheck = {s: not (d[0] > d[1]) for s, d in by_sem.items()}
    return {"crosscheck": crosscheck}

def act(state, episode, observe):
    views = episode["views"]
    if "bse_high" not in views:
        return {"action": "abstain"}
    h = observe("bse_high")
    if h["fraction_std"] > STD_MAX:
        return {"action": "abstain"}
    f = h["fraction"]
    if state["crosscheck"].get(episode["sem"], True):
        if "se_high" not in views:
            return {"action": "abstain"}
        s = observe("se_high")
        if abs(f - s["fraction"]) > AGREE_PP:
            return {"action": "abstain"}
    return {"action": "accept", "fraction": float(f)}
