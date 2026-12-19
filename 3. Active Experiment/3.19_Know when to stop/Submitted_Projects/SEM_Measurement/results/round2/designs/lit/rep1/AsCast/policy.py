
# Fixed, auditable thresholds (chosen on pooled training data; see design notes).
P = dict(
    a_agree=0.03,  # R1: max |se_low - bse_low| fraction difference
    a_unc=0.10,    # R1: max se_low uncertain_px
    sl_unc=0.04,   # R2: max se_low uncertain_px for a stand-alone accept
    sl_std=0.005,  # R2: max se_low ensemble fraction_std
    h_unc=0.10,    # R3: max se_high uncertain_px
    h_std=0.01,    # R3: max se_high ensemble fraction_std
)

def fit(train_episodes):
    # No data-dependent fitting: thresholds are fixed constants so the policy
    # stays the same for any specimen and can be audited.
    return dict(P)

def act(state, episode, observe):
    p = state
    V = episode['views']
    b = observe('bse_low')  # already paid for
    # Stage 1: cheap SE view
    if 'se_low' in V:
        s = observe('se_low')
        # R1: two independent detectors agree and the SE map is mostly confident
        if abs(s['fraction'] - b['fraction']) <= p['a_agree'] and s['uncertain_px'] < p['a_unc']:
            return {"action": "accept", "fraction": float(s['fraction'])}
        # R2: SE low-dwell is very confident by itself
        if s['uncertain_px'] < p['sl_unc'] and s['fraction_std'] < p['sl_std']:
            return {"action": "accept", "fraction": float(s['fraction'])}
    # Stage 2: expensive SE high-dwell view
    if 'se_high' in V:
        h = observe('se_high')
        # R3: accept se_high when the ensemble is confident
        if h['uncertain_px'] < p['h_unc'] and h['fraction_std'] < p['h_std']:
            return {"action": "accept", "fraction": float(h['fraction'])}
    # R4: otherwise abstain
    return {"action": "abstain"}
