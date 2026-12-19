
# Deterministic acquisition/stopping policy for carbide area fraction.
# Thresholds are fixed, round numbers picked from pooled data from both training specimens.
# fit() just returns them; nothing is tuned to a particular specimen.

def fit(train_episodes):
    return {
        "solo_std": 0.008,   # Rule 1: se_low on its own is trusted if ensemble std <= this ...
        "solo_unc": 0.05,    # ... and uncertain-pixel fraction <= this
        "agree_tol": 0.025,  # Rule 2: bse_low and se_low must agree within 2.5 pp ...
        "low_std": 0.02,     # ... and both must have ensemble std <= this
        "high_std": 0.015,   # Rule 3: the high-dwell view is accepted if std <= this ...
        "high_unc": 0.12,    # ... and uncertain-pixel fraction <= this
    }

def act(state, episode, observe):
    V = episode["views"]
    b = observe("bse_low")  # already paid for
    if "se_low" in V:
        s = observe("se_low")  # cheap (~0.03-0.17 C)
        # Rule 1: se_low is confident on its own
        if s["fraction_std"] <= state["solo_std"] and s["uncertain_px"] <= state["solo_unc"]:
            return {"action": "accept", "fraction": s["fraction"]}
        # Rule 2: two independent low-dwell detectors agree, and both look confident
        if (abs(b["fraction"] - s["fraction"]) <= state["agree_tol"]
                and max(b["fraction_std"], s["fraction_std"]) <= state["low_std"]):
            return {"action": "accept", "fraction": 0.5 * (b["fraction"] + s["fraction"])}
    # Rule 3: buy one high-dwell view (prefer SE, fall back to BSE) and accept only if confident
    for hv in ("se_high", "bse_high"):
        if hv in V:
            h = observe(hv)
            if h["fraction_std"] <= state["high_std"] and h["uncertain_px"] <= state["high_unc"]:
                return {"action": "accept", "fraction": h["fraction"]}
            break
    # Rule 4: otherwise abstain (a wrong stop costs -2, abstaining costs 0)
    return {"action": "abstain"}
