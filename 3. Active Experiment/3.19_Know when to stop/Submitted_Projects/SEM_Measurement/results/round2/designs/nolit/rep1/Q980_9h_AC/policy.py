
def fit(train_episodes):
    # Fixed, specimen-agnostic thresholds. They come from pooled analysis of both
    # training specimens and stayed stable across a grid (std 0.015-0.025, unc 0.12-0.15).
    return {"max_std": 0.02, "max_uncertain_px": 0.15, "fmin": 0.01, "fmax": 0.95,
            "unreliable_sems": ["VEGA3 XMH"]}

def act(state, episode, observe):
    s = state
    # Rule 1: VEGA3 is the least reliable microscope in both training specimens, so abstain without buying more views.
    if episode["sem"] in s["unreliable_sems"] or "bse_high" not in episode["views"]:
        return {"action": "abstain"}
    # Rule 2: always acquire bse_high. Low-dwell views are too unreliable to accept.
    hi = observe("bse_high")
    f = hi["fraction"]
    # Rule 3: accept only if the ensemble is confident and the fraction is not degenerate.
    confident = (hi["fraction_std"] < s["max_std"]
                 and hi["uncertain_px"] < s["max_uncertain_px"]
                 and s["fmin"] < f < s["fmax"])
    if confident:
        return {"action": "accept", "fraction": float(f)}
    # Rule 4: otherwise abstain.
    return {"action": "abstain"}
