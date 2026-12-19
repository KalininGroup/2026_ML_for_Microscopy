
# Rule-based acquire-and-stop policy for eutectic carbide fraction (HCCI).
HS_MAX = 0.02        # R3: max ensemble std of the bse_high fraction to accept
AGR_MAX = 0.08       # R3: max |bse_high - bse_low| fraction disagreement to accept
LOW_STD_SKIP = 0.10  # R2: if bse_low ensemble std exceeds this, abstain without buying bse_high


def fit(train_episodes):
    # Fixed thresholds. Per-cell learning did not carry over between specimens in CV.
    return {}


def _blocked(episode):
    # R1: abstain right away (no extra cost) in conditions where bse_high was unreliable on BOTH specimens.
    sem = str(episode.get("sem", ""))
    kv = float(episode.get("kv", 0))
    if sem.startswith("VEGA3"):
        return True
    if kv <= 5000 and not sem.startswith("Helios"):
        return True
    return False


def act(state, episode, observe):
    if _blocked(episode) or "bse_high" not in episode["views"]:
        return {"action": "abstain"}
    l = observe("bse_low")                      # already paid for
    if l["fraction_std"] > LOW_STD_SKIP:        # R2: hopeless case, save the cost of bse_high
        return {"action": "abstain"}
    h = observe("bse_high")                     # R3: buy the high-dwell BSE view
    if h["fraction_std"] < HS_MAX and abs(h["fraction"] - l["fraction"]) < AGR_MAX:
        return {"action": "accept", "fraction": float(h["fraction"])}  # R4: report bse_high
    return {"action": "abstain"}
