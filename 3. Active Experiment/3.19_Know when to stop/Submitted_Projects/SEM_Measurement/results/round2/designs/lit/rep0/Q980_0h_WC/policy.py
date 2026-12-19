
# Two-stage BSE consistency policy for eutectic-carbide area fraction.
# Fixed thresholds (no fitted per-cell corrections): auditable and specimen-agnostic.

def fit(train_episodes):
    # Thresholds chosen on a flat plateau of a small grid search on the training
    # specimens; set to the conservative side of that plateau.
    return {
        "T0": 0.05,  # max allowed bse_low uncertainty before paying for bse_high
        "A": 0.04,   # max |bse_high - bse_low| fraction disagreement to accept
        "TH": 0.02,  # max allowed bse_high uncertainty to accept
    }

def _unc(d):
    # Uncertainty = the larger of the ensemble std of the fraction and the
    # gap between the soft (mean-probability) and hard (thresholded) fraction.
    return max(d["fraction_std"], abs(d["fraction_soft"] - d["fraction"]))

def act(state, episode, observe):
    lo = observe("bse_low")  # already paid
    # Rule 1: hopeless prescreen - abstain cheaply if bse_low is already uncertain
    # or if no bse_high view exists.
    if _unc(lo) > state["T0"] or "bse_high" not in episode["views"]:
        return {"action": "abstain"}
    # Rule 2: acquire bse_high (only additional view ever acquired).
    hi = observe("bse_high")
    # Rule 3: accept bse_high fraction only if it is confident AND agrees with bse_low.
    if abs(hi["fraction"] - lo["fraction"]) < state["A"] and _unc(hi) < state["TH"]:
        return {"action": "accept", "fraction": float(hi["fraction"])}
    # Rule 4: otherwise abstain.
    return {"action": "abstain"}
