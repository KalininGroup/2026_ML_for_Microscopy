
# Gated two-step policy: free bse_low -> (optional) bse_high -> accept or abstain.
# Gates are fixed thresholds; only the saturation bound is computed from training data.

def fit(train_episodes):
    refs = [e["reference_fraction"] for e in train_episodes]
    return {
        # stricter gates off the segmenter's training voltage (5 kV, 20 kV)
        "strict": {"low_std": 0.005, "low_upx": 0.10, "high_std": 0.015, "high_upx": 0.10},
        # looser gates at 10 kV (the segmenter's training voltage)
        "loose":  {"low_std": 0.008, "low_upx": 0.10, "high_std": 0.025, "high_upx": 0.12},
        "soft_gap": 0.03,                         # max |hard fraction - mean probability|
        "min_frac": 0.02,                         # below this: collapsed/empty segmentation
        "max_frac": min(0.90, max(refs) + 0.15),  # above this: saturated (all-carbide) segmentation
    }

def _trust(d, s, std_t, upx_t):
    f = d["fraction"]
    return (d["fraction_std"] <= std_t
            and d["uncertain_px"] <= upx_t
            and abs(f - d["fraction_soft"]) <= s["soft_gap"]
            and s["min_frac"] <= f <= s["max_frac"])

def act(state, episode, observe):
    s = state
    g = s["loose"] if episode["kv"] == 10000 else s["strict"]
    # Rule 1: bse_low is already paid for; accept it if it passes the gate.
    low = observe("bse_low")
    if _trust(low, s, g["low_std"], g["low_upx"]):
        return {"action": "accept", "fraction": float(low["fraction"])}
    # Rule 2: otherwise acquire bse_high (about 1 C) and accept it if it passes the gate.
    if "bse_high" in episode["views"]:
        high = observe("bse_high")
        if _trust(high, s, g["high_std"], g["high_upx"]):
            return {"action": "accept", "fraction": float(high["fraction"])}
    # Rule 3: otherwise abstain.
    return {"action": "abstain"}
