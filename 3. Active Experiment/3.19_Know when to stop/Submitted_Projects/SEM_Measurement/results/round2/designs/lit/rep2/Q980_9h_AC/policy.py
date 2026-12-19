
# Deterministic acquisition-and-stopping policy for carbide area fraction (HCCI, SEM).
# Global rules only (no per-condition lookup tables) so it carries over to an unseen specimen.

THRESH = {
    "VALID_MIN": 0.03,   # predicted fraction below this = collapsed/empty segmentation -> not trusted
    "VALID_MAX": 0.97,
    "LO_STD": 0.015,     # max ensemble std for a low-dwell view used in Stage 1
    "LO_AGREE": 0.02,    # max |bse_low - se_low| needed to accept in Stage 1
    "PRE_UNC": 0.30,     # bse_low uncertain_px above this -> tile/condition hopeless, abstain without paying for high dwell
    "HI_STD": 0.03,      # max ensemble std for each high-dwell view
    "HI_AGREE": 0.05,    # max disagreement between the two high-dwell detectors
}
HIGH_ORDER = ("bse_high", "se_high", "inlens_high")


def _valid(o, T):
    return T["VALID_MIN"] <= o["fraction"] <= T["VALID_MAX"]


def _decide(T, views, observe):
    # Rule 0: bse_low is already paid for.
    b = observe("bse_low")
    # Rule 1 (Stage 1, cheap): bse_low and se_low both confident, valid and within 2 pp -> accept their mean.
    if _valid(b, T) and b["fraction_std"] <= T["LO_STD"] and "se_low" in views:
        s = observe("se_low")
        if _valid(s, T) and s["fraction_std"] <= T["LO_STD"] and abs(s["fraction"] - b["fraction"]) <= T["LO_AGREE"]:
            return 0.5 * (b["fraction"] + s["fraction"])
    # Rule 2 (pre-gate): very uncertain bse_low -> abstain before buying expensive views.
    if b["uncertain_px"] > T["PRE_UNC"]:
        return None
    # Rule 3 (Stage 2): two high-dwell views from different detectors (bse_high first, then se_high, else inlens_high).
    hs = [v for v in HIGH_ORDER if v in views]
    if len(hs) < 2:
        return None
    a = observe(hs[0])
    if not _valid(a, T) or a["fraction_std"] > T["HI_STD"]:
        return None              # stop early: don't pay for the second view
    c = observe(hs[1])
    if not _valid(c, T) or c["fraction_std"] > T["HI_STD"]:
        return None
    # Rule 4: accept the mean only if the two detectors agree; otherwise abstain.
    if abs(a["fraction"] - c["fraction"]) <= T["HI_AGREE"]:
        return 0.5 * (a["fraction"] + c["fraction"])
    return None


def fit(train_episodes):
    # Thresholds picked by hand from analysis of both training specimens; nothing is fitted per condition
    # (a per-(microscope,kV) gate fitted on one specimen lowered cross-specimen utility, so it was dropped).
    return dict(THRESH)


def act(state, episode, observe):
    T = state if state else THRESH
    f = _decide(T, episode["views"], observe)
    if f is None:
        return {"action": "abstain"}
    return {"action": "accept", "fraction": float(f)}
