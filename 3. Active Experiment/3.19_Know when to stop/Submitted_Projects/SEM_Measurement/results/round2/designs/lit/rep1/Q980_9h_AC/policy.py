
# Acquisition-and-stopping policy for HCCI eutectic-carbide area fraction.
# Deterministic, no learned parameters (fit returns {}); all thresholds fixed in the open.

S1, U1 = 0.01, 0.10   # strict: a single high-dwell view may be accepted on its own
S2, U2 = 0.03, 0.20   # loose: a view may take part in a two-view agreement check
AGREE = 0.04          # two views must agree within 4 percentage points
ORDER = ("se_high", "bse_high")   # acquisition order (first available is acquired first)

def _confident(d, s, u):
    return d["fraction_std"] <= s and d["uncertain_px"] <= u

def fit(train_episodes):
    return {}

def act(state, episode, observe):
    # Rule 0: bse_low (already paid) is never used to accept.
    avail = [v for v in ORDER if v in episode["views"]]
    if not avail:
        return {"action": "abstain"}
    # Rule 1: acquire first high-dwell view (se_high, else bse_high).
    a = observe(avail[0])
    # Rule 2: accept it alone if the ensemble is strictly confident.
    if _confident(a, S1, U1):
        return {"action": "accept", "fraction": float(a["fraction"])}
    # Rule 3: if it is not even loosely confident, or no second view exists, abstain
    #         (a second view could not lead to acceptance, so don't pay for it).
    if len(avail) < 2 or not _confident(a, S2, U2):
        return {"action": "abstain"}
    # Rule 4: acquire the second high-dwell view; accept the mean if both are loosely
    #         confident and agree within 4 pp; otherwise abstain.
    b = observe(avail[1])
    if _confident(b, S2, U2) and abs(a["fraction"] - b["fraction"]) <= AGREE:
        return {"action": "accept", "fraction": float(0.5 * (a["fraction"] + b["fraction"]))}
    return {"action": "abstain"}
