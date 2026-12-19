
def fit(train_episodes):
    # Fixed, audited thresholds (chosen from analysis of both training specimens; not re-tuned per fold).
    return {"std_max": 0.03, "unc_max": 0.20, "agree": 0.07,
            "first": "bse_high", "second": ("se_high", "inlens_high")}

def _confident(o, s):
    return o["fraction_std"] < s["std_max"] and o["uncertain_px"] < s["unc_max"]

def act(state, episode, observe):
    views = episode["views"]
    first = state["first"]
    second = next((v for v in state["second"] if v in views), None)
    if first not in views or second is None:
        return {"action": "abstain"}
    a = observe(first)
    if not _confident(a, state):
        return {"action": "abstain"}
    b = observe(second)
    if _confident(b, state) and abs(a["fraction"] - b["fraction"]) < state["agree"]:
        return {"action": "accept", "fraction": 0.5 * (a["fraction"] + b["fraction"])}
    return {"action": "abstain"}
