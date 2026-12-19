"""Is 'distance to the nearest past pick' a strategy, or a by-product?

The feature is computed from the agent's own past choices, so if the agent
simply likes a kind of place, its past picks sit in those places and every
future pick is automatically near one. Test: recompute the feature from a
DIFFERENT run's history on the same menus. If a foreign history predicts just
as well, the feature is a proxy for where the attractive patches are, not for
the agent returning to its own tracks.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import clogit as CL
import common as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
F = C.USED_FEATURES
HI = F.index('dist_min_hist')
PI = F.index('dist_prev')


def hist_feats(pos, chosen_hist):
    """distance from each candidate to the nearest point in chosen_hist (per step)."""
    n, J = pos.shape[0], pos.shape[1]
    out = np.zeros((n, J)); outp = np.zeros((n, J))
    for t in range(n):
        pc = pos[t].astype(float)
        H = np.asarray(chosen_hist[:t], float) if t else np.array([[128.0, 128.0]])
        dmat = np.hypot(pc[:, None, 0] - H[None, :, 0], pc[:, None, 1] - H[None, :, 1])
        out[t] = dmat.min(1)
        prev = H[-1]
        outp[t] = np.hypot(pc[:, 0] - prev[0], pc[:, 1] - prev[1])
    return out, outp


def main():
    d = np.load(os.path.join(RES, 'features.npz'))
    Xs = {n: C.sel(d[n + '_X']).copy() for n in C.TRACES}
    ys = {n: d[n + '_y'] for n in C.TRACES}
    pos = {n: d[n + '_pos'] for n in C.TRACES}
    GPT = ['gpt_decision_trace_0', 'gpt_decision_trace_1', 'gpt_decision_trace_2']
    out = {'note': __doc__.strip().split('\n')[0]}

    # own-history rule: pick the candidate nearest to any earlier pick
    res = {}
    for g in GPT:
        X, y = Xs[g], ys[g]
        own = int((X[:, :, HI].argmin(1) == y).sum())
        res[g] = {'own_history_rule_hits': own, 'n': len(y),
                  'own_history_ci': CL.wilson(own, len(y))}
    # foreign history: same menus (gpt_0 and gpt_1 share them), other run's picks,
    # and a random walk over the offered candidates as a second null
    rng = np.random.default_rng(21)
    for g in GPT:
        chosen_self = [tuple(pos[g][t, ys[g][t]]) for t in range(100)]
        for src in GPT:
            if src == g:
                continue
            if not np.array_equal(np.sort(pos[g].reshape(-1, 2), axis=0),
                                  np.sort(pos[src].reshape(-1, 2), axis=0)):
                continue  # menus differ, the swap is not comparable
            foreign = [tuple(pos[src][t, ys[src][t]]) for t in range(100)]
            hh, _ = hist_feats(pos[g], foreign)
            hits = int((hh.argmin(1) == ys[g]).sum())
            res[g]['foreign_history_%s_hits' % src] = hits
            res[g]['foreign_history_%s_ci' % src] = CL.wilson(hits, 100)
        rnd_hits = []
        for s in range(20):
            rg = np.random.default_rng(300 + s)
            rnd = [tuple(pos[g][t, rg.integers(0, 20)]) for t in range(100)]
            hh, _ = hist_feats(pos[g], rnd)
            rnd_hits.append(int((hh.argmin(1) == ys[g]).sum()))
        res[g]['random_history_hits_mean'] = float(np.mean(rnd_hits))
        res[g]['random_history_hits_all'] = rnd_hits
        res[g]['random_history_ci'] = CL.wilson(int(sum(rnd_hits)), 100 * len(rnd_hits))
    out['nearest_past_pick_rule'] = res

    # Past versus future: is proximity to its own picks a sequential habit, or
    # just a within-run taste for one part of the image? Proximity to the k picks
    # the run made AFTER step t cannot be a cause of the choice at step t, so if
    # future picks predict as well as past ones the effect is spatial clustering.
    pf = {}
    for g in GPT:
        P, Y = pos[g], ys[g]
        for k in (5, 100):
            hp = np.zeros((100, 20)); hf = np.zeros((100, 20))
            for t in range(100):
                pc = P[t].astype(float)
                past = [tuple(P[u, Y[u]]) for u in range(max(0, t - k), t)] or [(128, 128)]
                fut = [tuple(P[u, Y[u]]) for u in range(t + 1, min(100, t + 1 + k))] or [(128, 128)]
                for arr, H in ((hp, past), (hf, fut)):
                    H = np.asarray(H, float)
                    arr[t] = np.hypot(pc[:, None, 0] - H[None, :, 0],
                                      pc[:, None, 1] - H[None, :, 1]).min(1)
            # steps where both sets are non-empty and of the stated size
            lo, hi = k, 100 - k if k < 100 else 100
            idx = np.arange(k, 100 - min(k, 99)) if k < 100 else np.arange(1, 99)
            php = int((hp[idx].argmin(1) == Y[idx]).sum())
            phf = int((hf[idx].argmin(1) == Y[idx]).sum())
            pf['%s_k%d' % (g, k)] = {'n': int(len(idx)), 'past_hits': php, 'future_hits': phf,
                                     'past_ci': CL.wilson(php, len(idx)),
                                     'future_ci': CL.wilson(phf, len(idx))}
    out['past_vs_future'] = pf

    # how local is the walk? distance moved vs what the menu offered
    loc = {}
    for g in GPT:
        X, y = Xs[g], ys[g]
        ch = X[np.arange(100), y, PI]
        off = X[:, :, PI]
        loc[g] = {'median_step_length_px': float(np.median(ch)),
                  'median_offered_distance_px': float(np.median(off)),
                  'chosen_is_nearest_to_previous': int((off.argmin(1) == y).sum())}
    out['locality'] = loc
    with open(os.path.join(RES, 'history_null.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


main()
