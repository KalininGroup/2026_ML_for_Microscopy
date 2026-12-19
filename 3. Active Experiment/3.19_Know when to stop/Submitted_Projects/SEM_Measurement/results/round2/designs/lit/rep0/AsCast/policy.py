
# Deterministic SEM acquisition/stopping policy for eutectic carbide area fraction.
# Rules (thresholds are fixed constants chosen from pooled training evidence, not refit per specimen):
#  R1: acquire se_low (cheap). Accept its fraction if ensemble std < 0.01.
#  R2: else, if se_low std < 0.03 AND |se_low - bse_low| < 0.02 (bse_low already paid), accept se_low.
#  R3: else acquire se_high (or, if absent, inlens_high then bse_high). Accept the first whose
#      std is below its threshold (se_high 0.02, inlens_high/bse_high 0.01).
#  R4: otherwise abstain.
# bse_low is never used as the estimate itself, only as a cross-check.

def fit(train_episodes):
    return {'se_low': 0.01, 'se_high': 0.02, 'bse_high': 0.01, 'inlens_high': 0.01,
            'agree_tol': 0.02, 'agree_std': 0.03}

def act(state, episode, observe):
    av = episode['views']
    if 'se_low' in av:
        o = observe('se_low')
        if o['fraction_std'] < state['se_low']:                       # R1
            return {'action': 'accept', 'fraction': float(o['fraction'])}
        b = observe('bse_low')                                         # already paid
        if (o['fraction_std'] < state['agree_std']
                and abs(o['fraction'] - b['fraction']) < state['agree_tol']):   # R2
            return {'action': 'accept', 'fraction': float(o['fraction'])}
    if 'se_high' in av:                                                # R3
        seq = ['se_high']
    else:
        seq = [v for v in ['inlens_high', 'bse_high'] if v in av]
    for v in seq:
        o = observe(v)
        if o['fraction_std'] < state[v]:
            return {'action': 'accept', 'fraction': float(o['fraction'])}
    return {'action': 'abstain'}                                       # R4
