
import numpy as np

# Policy: cheap triage on bse_low -> per-condition trust gate -> buy bse_high -> accept only if
# the ensemble is confident and the prediction is not saturated; otherwise abstain.
CFG = dict(
    view='bse_high',   # the only extra view ever acquired
    t=0.02,            # max ensemble std of bse_high fraction to accept
    prior=4.0,         # pseudo-count shrinking per-condition accuracy toward pooled accuracy
    trust=0.8,         # min estimated accuracy-when-confident for a (sem, kV) condition
    low_gate=0.06,     # max ensemble std on bse_low to justify paying for bse_high
    sat_hi=0.9,        # reject saturated predictions (reference fractions never exceed ~0.71)
    tol=0.05,          # scoring tolerance (5 pp)
)

def fit(train):
    v, t = CFG['view'], CFG['t']
    conf, raw, allc = {}, {}, []
    for x in train:
        d = x['views'].get(v)
        if d is None:
            continue
        c = abs(d['fraction'] - x['reference_fraction']) <= CFG['tol']
        key = (x['sem'], x['kv'])
        raw.setdefault(key, []).append(c)
        if d['fraction_std'] <= t and x['views']['bse_low']['fraction_std'] <= CFG['low_gate']:
            conf.setdefault(key, []).append(c)
            allc.append(c)
    p0 = float(np.mean(allc)) if allc else 0.5
    tab = {'default': p0}
    for key, l in raw.items():
        lc = conf.get(key, [])
        if lc:
            # accuracy of accepted (confident) predictions in this condition, shrunk to pooled p0
            tab[key] = (sum(lc) + CFG['prior'] * p0) / (len(lc) + CFG['prior'])
        else:
            # no confident evidence in this condition: fall back to the cell's raw bse_high accuracy
            tab[key] = float(np.mean(l))
    return tab

def act(state, ep, observe):
    lo = observe('bse_low')  # already paid
    if lo['fraction_std'] > CFG['low_gate']:
        return {'action': 'abstain'}
    v = CFG['view']
    if v not in ep['views']:
        return {'action': 'abstain'}
    if state.get((ep['sem'], ep['kv']), state['default']) < CFG['trust']:
        return {'action': 'abstain'}
    o = observe(v)
    if o['fraction_std'] <= CFG['t'] and o['fraction'] <= CFG['sat_hi']:
        return {'action': 'accept', 'fraction': float(o['fraction'])}
    return {'action': 'abstain'}
