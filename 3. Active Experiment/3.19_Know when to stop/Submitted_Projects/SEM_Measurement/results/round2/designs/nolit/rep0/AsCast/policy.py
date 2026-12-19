
# Deterministic two-stage acquire-then-stop policy for SEM carbide area fraction.
# Thresholds are fixed constants chosen from training-data analysis (not tuned per specimen).

def fit(train_episodes):
    return {
        "agree_low": 0.03,       # max |se_low - bse_low| for the cheap agreement rule
        "std_low_agree": 0.015,  # max se_low ensemble std for the agreement rule
        "std_low_alone": 0.008,  # max se_low ensemble std for the stand-alone rule
        "unc_low_alone": 0.06,   # max se_low uncertain-pixel fraction for the stand-alone rule
        "std_high": 0.01,        # max ensemble std for accepting a high-dwell view
        "unc_high": 0.08,        # max uncertain-pixel fraction for accepting a high-dwell view
    }

def act(state, episode, observe):
    views = episode["views"]
    b = observe("bse_low")  # already paid

    # Stage 1: cheap SE low-dwell view (~0.03-0.17 C).
    if "se_low" in views:
        s = observe("se_low")
        agree = (abs(s["fraction"] - b["fraction"]) <= state["agree_low"]
                 and s["fraction_std"] <= state["std_low_agree"])
        alone = (s["fraction_std"] <= state["std_low_alone"]
                 and s["uncertain_px"] <= state["unc_low_alone"])
        if agree or alone:
            return {"action": "accept", "fraction": s["fraction"]}

    # Stage 2: one high-dwell view (SE preferred; BSE only if SE high is unavailable).
    hv = "se_high" if "se_high" in views else ("bse_high" if "bse_high" in views else None)
    if hv is not None:
        h = observe(hv)
        if h["fraction_std"] <= state["std_high"] and h["uncertain_px"] <= state["unc_high"]:
            return {"action": "accept", "fraction": h["fraction"]}

    # Stage 3: still unsure, so abstain (a wrong stop costs 2, abstaining costs 0).
    return {"action": "abstain"}
