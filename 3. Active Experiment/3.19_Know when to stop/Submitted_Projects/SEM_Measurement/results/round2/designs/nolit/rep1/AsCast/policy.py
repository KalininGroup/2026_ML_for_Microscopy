
# Deterministic cascade: cheap cross-detector agreement -> high-dwell SE -> high-dwell BSE fallback -> abstain.
S1 = 0.02   # max ensemble std of se_low to accept the cheap estimate
D1 = 0.03   # max |se_low - bse_low| (cross-detector agreement) to accept the cheap estimate
S2 = 0.02   # max ensemble std of se_high to accept it
S3 = 0.01   # max ensemble std of bse_high (only used when se_high is unavailable)

def fit(train_episodes):
    # Fixed, audited thresholds; nothing is fitted per microscope/voltage on purpose
    # (only two training specimens -> condition cells too small to trust).
    return {"S1": S1, "D1": D1, "S2": S2, "S3": S3}

def _clip(f):
    return float(min(1.0, max(0.0, f)))

def act(state, episode, observe):
    st = state if isinstance(state, dict) else {}
    s1 = st.get("S1", S1); d1 = st.get("D1", D1); s2 = st.get("S2", S2); s3 = st.get("S3", S3)
    views = episode.get("views", {})
    b = observe("bse_low") if "bse_low" in views else None   # already paid
    # Rule 1: cheap SE view; accept if confident AND agrees with the independent BSE view.
    if "se_low" in views:
        s = observe("se_low")
        if b is not None and s["fraction_std"] < s1 and abs(s["fraction"] - b["fraction"]) < d1:
            return {"action": "accept", "fraction": _clip(s["fraction"])}
    # Rule 2: high-dwell SE (most reliable view across all microscopes/voltages); accept if confident.
    if "se_high" in views:
        h = observe("se_high")
        if h["fraction_std"] < s2:
            return {"action": "accept", "fraction": _clip(h["fraction"])}
        return {"action": "abstain"}
    # Rule 3: no se_high available -> high-dwell BSE with a stricter confidence bar.
    if "bse_high" in views:
        h = observe("bse_high")
        if h["fraction_std"] < s3:
            return {"action": "accept", "fraction": _clip(h["fraction"])}
    # Rule 4: otherwise abstain.
    return {"action": "abstain"}
