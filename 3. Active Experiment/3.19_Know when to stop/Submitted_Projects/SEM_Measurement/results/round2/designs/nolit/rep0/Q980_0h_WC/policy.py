
# Acquisition-and-stopping policy for SEM carbide area fraction.
# Rules (all fixed thresholds; nothing is learned per microscope/voltage cell):
#  R1  bse_low (already paid for): accept it right away only if the ensemble is very sure
#      (fraction_std < 0.01, uncertain_px < 0.10) and the fraction is not extreme (0.02 < f < 0.90).
#  R2  If bse_low reports a saturated fraction (> 0.90), abstain without buying more views.
#  R3  Otherwise acquire bse_high. Accept it if fraction_std < 0.05, uncertain_px < 0.20 and
#      0.02 < f < 0.90; otherwise abstain.
#  SE and InLens views are never acquired.

LOW_MAX_STD, LOW_MAX_UPX = 0.01, 0.10
HIGH_MAX_STD, HIGH_MAX_UPX = 0.05, 0.20
FMIN, FMAX = 0.02, 0.90


def _confident(d, max_std, max_upx):
    return (d["fraction_std"] < max_std and d["uncertain_px"] < max_upx
            and FMIN < d["fraction"] < FMAX)


def fit(train_episodes):
    # Fixed thresholds chosen during design; no per-cell state, so nothing to fit.
    return None


def act(state, episode, observe):
    lo = observe("bse_low")
    if _confident(lo, LOW_MAX_STD, LOW_MAX_UPX):          # R1
        return {"action": "accept", "fraction": float(lo["fraction"])}
    if lo["fraction"] > FMAX:                             # R2
        return {"action": "abstain"}
    if "bse_high" not in episode["views"]:
        return {"action": "abstain"}
    hi = observe("bse_high")                              # R3
    if _confident(hi, HIGH_MAX_STD, HIGH_MAX_UPX):
        return {"action": "accept", "fraction": float(hi["fraction"])}
    return {"action": "abstain"}
