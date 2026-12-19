"""Localise every candidate patch, build the feature tables, run cheap diagnostics."""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import common as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, 'data', 'data')
RES = os.path.join(ROOT, 'results')
os.makedirs(RES, exist_ok=True)

img = C.load_image(DATA)
idx = C.build_index(img)
print('image', img.shape, 'windows indexed', idx['means'].size)

out = {}
rep = {'n_traces': len(C.TRACES), 'features': C.FEATURES, 'traces': {}}
for name in C.TRACES:
    t = C.build_table(DATA, name, img, idx)
    steps = C.load_trace(DATA, name)
    # localisation check: located centre of the chosen patch must equal 'position'
    ok = 0
    for i, s in enumerate(steps):
        if tuple(t['pos'][i, t['y'][i]]) == tuple(s['position']):
            ok += 1
    nloc = int((t['pos'][:, :, 0] >= 0).sum())
    cnt = np.bincount(t['y'], minlength=20)
    rep['traces'][name] = {
        'n_steps': int(len(t['y'])),
        'candidates_located': nloc, 'candidates_total': int(t['pos'][:, :, 0].size),
        'chosen_position_matches': ok,
        'slot_histogram': cnt.tolist(),
        'slot_chi2_p': None,
    }
    out[name + '_X'] = t['X']; out[name + '_y'] = t['y']; out[name + '_pos'] = t['pos']
    print(name, 'located %d/%d' % (nloc, t['pos'][:, :, 0].size),
          'pos match %d/%d' % (ok, len(t['y'])))

np.savez_compressed(os.path.join(RES, 'features.npz'), **out)

# --- diagnostic 1: slot (index) bias -----------------------------------------
from scipy import stats
for name in C.TRACES:
    cnt = np.array(rep['traces'][name]['slot_histogram'])
    chi2, p = stats.chisquare(cnt)
    rep['traces'][name]['slot_chi2_p'] = float(p)

# --- diagnostic 2: shared menus ----------------------------------------------
sig = {}
for name in C.TRACES:
    P = out[name + '_pos']
    sig[name] = [frozenset(map(tuple, P[i])) for i in range(P.shape[0])]
share = {}
for i, a in enumerate(C.TRACES):
    for b in C.TRACES[i + 1:]:
        same = sum(1 for k in range(len(sig[a])) if sig[a][k] == sig[b][k])
        anyshare = len(set(sig[a]) & set(sig[b]))
        if same or anyshare:
            share['%s|%s' % (a, b)] = {'same_menu_same_step': same, 'shared_menus_any_step': anyshare}
rep['shared_menus'] = share

# --- diagnostic 3: is the choice the menu argmax/argmin of a single feature? ---
rank = {}
for name in C.TRACES:
    X, y = out[name + '_X'], out[name + '_y']
    r = {}
    for f, fn in enumerate(C.FEATURES):
        amax = int((X[:, :, f].argmax(axis=1) == y).sum())
        amin = int((X[:, :, f].argmin(axis=1) == y).sum())
        # mean percentile rank of the chosen candidate
        pr = float(np.mean([(X[i, :, f] < X[i, y[i], f]).mean() for i in range(len(y))]))
        r[fn] = {'argmax_hits': amax, 'argmin_hits': amin, 'mean_pct_rank': pr}
    rank[name] = r
rep['single_feature'] = rank

# --- recurring pairs (power of a WARP/Afriat test) ---------------------------
from itertools import combinations
pairs = {}
for name in ['gpt_decision_trace_0', 'gpt_decision_trace_1', 'gpt_decision_trace_2']:
    P = out[name + '_pos']
    seen = {}
    for i in range(P.shape[0]):
        for a, b in combinations(sorted(map(tuple, P[i])), 2):
            seen[(a, b)] = seen.get((a, b), 0) + 1
    pairs[name] = {'distinct_pairs': len(seen), 'pairs_seen_twice_or_more': sum(1 for v in seen.values() if v > 1)}
# pooled over the three GPT traces
seen = {}
for name in ['gpt_decision_trace_0', 'gpt_decision_trace_1', 'gpt_decision_trace_2']:
    P = out[name + '_pos']
    for i in range(P.shape[0]):
        for a, b in combinations(sorted(map(tuple, P[i])), 2):
            seen[(a, b)] = seen.get((a, b), 0) + 1
pairs['gpt_pooled'] = {'distinct_pairs': len(seen), 'pairs_seen_twice_or_more': sum(1 for v in seen.values() if v > 1)}
rep['recurring_pairs'] = pairs

with open(os.path.join(RES, 'diagnostics.json'), 'w') as f:
    json.dump(rep, f, indent=1)
print(json.dumps({k: rep[k] for k in ('shared_menus', 'recurring_pairs')}, indent=1))
for name in C.TRACES:
    tr = rep['traces'][name]
    best = sorted(rank[name].items(), key=lambda kv: -max(kv[1]['argmax_hits'], kv[1]['argmin_hits']))[:3]
    print(name, 'slot chi2 p=%.3g' % tr['slot_chi2_p'],
          'best single feature:', [(k, v['argmax_hits'], v['argmin_hits']) for k, v in best])
