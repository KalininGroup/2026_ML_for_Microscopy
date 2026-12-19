"""Is the agent's choice sequence consistent with ANY single preference function?

Three tests:
  T1  direct WARP test on the 100 menus that two GPT runs share;
  T2  what the run-to-run agreement rate implies;
  T3  the largest fraction of one run's choices that any linear utility on our
      features can rationalise (a Houtman-Maks style index), calibrated against
      coin flips and against a simulated trace with a near-deterministic rule.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import clogit as CL
import common as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
F = C.USED_FEATURES


def max_rationalised(X, y, seeds=6, lams=(0.001, 0.01, 0.1), seed=0):
    """Lower bound on the Houtman-Maks index: the best training top-1 hit rate
    any linear utility reaches, over random restarts and weak penalties."""
    rng = np.random.default_rng(seed)
    best = 0.0
    for lam in lams:
        for s in range(seeds):
            w0 = rng.normal(size=X.shape[2]) * (0 if s == 0 else 1.0)
            w = CL.fit(X, y, lam, w0=w0)
            best = max(best, CL.accuracy(w, X, y))
    return best


def main():
    d = np.load(os.path.join(RES, 'features.npz'))
    Xs = {n: C.sel(d[n + '_X']) for n in C.TRACES}
    ys = {n: d[n + '_y'] for n in C.TRACES}
    pos = {n: d[n + '_pos'] for n in C.TRACES}
    out = {}

    # ---- T1: WARP on shared menus --------------------------------------
    a, b = ys['gpt_decision_trace_0'], ys['gpt_decision_trace_1']
    same_menu = np.array([set(map(tuple, pos['gpt_decision_trace_0'][i])) ==
                          set(map(tuple, pos['gpt_decision_trace_1'][i])) for i in range(100)])
    dis = int((a != b).sum())
    # could a history-dependent rule explain the switch? For each disagreement,
    # ask whether the candidate run 0 chose was close to a place run 1 had
    # already visited (so run 1 had a reason to avoid it) and vice versa.
    # The runs follow a history-dependent rule (see results/history_null.json), and
    # their histories diverge, so ask how often that rule alone already points the
    # two runs at different candidates on the same menu.
    hidx = F.index('dist_min_hist')
    r0 = Xs['gpt_decision_trace_0'][:, :, hidx].argmin(1)
    r1 = Xs['gpt_decision_trace_1'][:, :, hidx].argmin(1)
    rule_differs = int((r0 != r1).sum())
    expl = int(np.sum((a != b) & (r0 != r1)))
    both_far = int(np.sum((a != b) & (r0 == r1)))
    out['T1_warp'] = {
        'menus_compared': int(same_menu.sum()),
        'identical_menus': bool(same_menu.all()),
        'disagreements': dis,
        'agreement': int((a == b).sum()),
        'menus_where_the_history_rule_points_the_two_runs_differently': rule_differs,
        'disagreements_where_the_history_rule_also_differs': expl,
        'disagreements_where_the_history_rule_agreed': both_far,
        'note': ('each disagreement on an identical menu is a direct contradiction for a deterministic '
                 'utility over patch features alone: run 0 reveals x > y and run 1 reveals y > x. A '
                 'history-dependent policy escapes the contradiction, which is why the divergence of the '
                 'two histories is counted here.')}

    # ---- T2: ceiling from run-to-run agreement --------------------------
    k = int((a == b).sum()); n = len(a)
    ci = CL.wilson(k, n)
    # expected agreement under the fitted pooled logit, for calibration
    fit = json.load(open(os.path.join(RES, 'fit_real.json')))
    w = np.array(fit['pooled_gpt_fit']['w'])
    Xall = np.concatenate([Xs[g] for g in ['gpt_decision_trace_0', 'gpt_decision_trace_1',
                                           'gpt_decision_trace_2']])
    m = Xall.reshape(-1, Xall.shape[2]).mean(0); s = Xall.reshape(-1, Xall.shape[2]).std(0); s[s == 0] = 1
    Xz = (Xs['gpt_decision_trace_0'] - m) / s
    u = Xz @ w; u -= u.max(1, keepdims=True); p = np.exp(u); p /= p.sum(1, keepdims=True)
    from scipy.stats import binom
    out['T2_ceiling'] = {
        'agreement_same_choice': k, 'n_menus': n, 'agreement': k / n, 'agreement_ci': ci,
        'chance_agreement': 0.05,
        'min_agreement_for_a_common_distribution': 0.05,
        'binomial_p_at_most_k_given_chance': float(binom.cdf(k, n, 0.05)),
        'model_expected_agreement_sum_p2': float((p ** 2).sum(1).mean()),
        'model_expected_top1': float(p.max(1).mean()),
        'note': ('If the two runs were independent draws from one menu-conditional distribution p, '
                 'their agreement would estimate sum p^2, which is at least 1/20 for any distribution '
                 'over 20 options. The observed agreement is below that floor, so the two runs are not '
                 'drawing from a common distribution. We therefore quote no accuracy ceiling.')}

    # ---- T3: largest rationalisable fraction ----------------------------
    rng = np.random.default_rng(11)
    t3 = {}
    for name in ['gpt_decision_trace_0', 'gpt_decision_trace_1', 'gpt_decision_trace_2',
                 'simulated_decision_trace_0', 'simulated_decision_trace_2']:
        Xz2, _ = CL.standardise(Xs[name], [])
        t3[name] = max_rationalised(Xz2, ys[name])
    # calibration: coin flips on the same menus (what an unrationalisable sequence scores)
    coin = []
    for s_ in range(5):
        yc = np.random.default_rng(200 + s_).integers(0, 20, 100)
        Xz2, _ = CL.standardise(Xs['gpt_decision_trace_0'], [])
        coin.append(max_rationalised(Xz2, yc, seed=s_))
    t3['coin_flip_calibration_mean'] = float(np.mean(coin))
    t3['coin_flip_calibration_all'] = coin
    t3['note'] = ('fraction of a run\'s 100 decisions that one linear utility can make the menu '
                  'argmax; coin flips give the level reachable by fitting noise with 12 free weights')
    out['T3_rationalisable_fraction'] = t3

    # ---- recurring-pair power note --------------------------------------
    diag = json.load(open(os.path.join(RES, 'diagnostics.json')))
    out['T4_classical_warp_power'] = {
        'distinct_candidate_pairs_within_gpt_0': diag['recurring_pairs']['gpt_decision_trace_0']['distinct_pairs'],
        'pairs_seen_twice_within_gpt_0': diag['recurring_pairs']['gpt_decision_trace_0']['pairs_seen_twice_or_more'],
        'note': ('within one run no pair of candidate patches is ever offered twice, so the classical '
                 'WARP/Afriat test on repeated pairs has no power inside a run; the power comes from the '
                 'organisers having given every run the same 100 menus')}

    with open(os.path.join(RES, 'consistency.json'), 'w') as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1)[:2500])


main()
