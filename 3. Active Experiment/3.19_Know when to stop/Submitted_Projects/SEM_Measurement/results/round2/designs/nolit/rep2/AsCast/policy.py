
AGREE_LOW = 0.03   # two cheap views must agree within 3 pp
UNC_LOW = 0.08     # se_low uncertain_px ceiling for a cheap accept
UNC_HIGH = 0.10    # high-dwell view uncertain_px ceiling for accept
HIGH_ORDER = ["se_high", "bse_high", "inlens_high"]

def fit(train_episodes):
    # Thresholds are fixed constants chosen from the training analysis (see design notes);
    # nothing is refit per specimen to avoid overfitting two specimens.
    return {"agree_low": AGREE_LOW, "unc_low": UNC_LOW, "unc_high": UNC_HIGH}

def act(state, episode, observe):
    views = episode["views"]
    b = observe("bse_low")  # already paid
    # Stage 1: cheap consensus on se_low
    if "se_low" in views:
        s = observe("se_low")
        if s["uncertain_px"] < state["unc_low"]:
            if abs(b["fraction"] - s["fraction"]) < state["agree_low"]:
                return {"action": "accept", "fraction": float(s["fraction"])}
            if "inlens_low" in views:
                i = observe("inlens_low")
                if abs(i["fraction"] - s["fraction"]) < state["agree_low"]:
                    return {"action": "accept", "fraction": float(s["fraction"])}
    # Stage 2: one high-dwell view (se_high preferred), accept only if confident
    for hv in HIGH_ORDER:
        if hv in views:
            h = observe(hv)
            if h["uncertain_px"] < state["unc_high"]:
                return {"action": "accept", "fraction": float(h["fraction"])}
            return {"action": "abstain"}
    return {"action": "abstain"}
