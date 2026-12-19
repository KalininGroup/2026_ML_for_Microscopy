"""Paired per-trial comparison on identical starts and stochastic streams (next tests 1 and 2 of the task record).

1. Exposure and damage, risk planner vs the built-in graph planner (and greedy, dose-aware): McNemar exact test on
   exact builds, paired differences of exposure and actions with bootstrap 95 % intervals, on all trials and on the
   trials both controllers complete.
2. Contribution of the learned MD rejection rate: the trained planner vs the same planner untrained (prior p_md = 2.5 %)
   and with p_md = 0 (pure planning on the published rate table). Reports how many trials give identical outcomes.

Run: python paired.py fenced_hexagon,hexagon,trimer 500 fast 1536 20261216   (writes paired_<targets>_<n>.json)
"""
import sys, json, math, time
import numpy as np
from atomfab_gym import FabricationEnv
from atomfab_gym.agents.reference import baseline
from risk_planner import RiskPlanner
from evaluate import PRESETS, run


def mcnemar(a, b):
    """exact two-sided McNemar p-value for paired booleans a, b"""
    n01 = int(np.sum(a & ~b)); n10 = int(np.sum(~a & b)); n = n01 + n10
    if n == 0: return n01, n10, 1.0
    k = min(n01, n10)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return n01, n10, min(1.0, p)


def boot(d, rng, B=4000):
    d = np.asarray(d, float)
    if len(d) == 0: return (float('nan'),) * 3
    idx = rng.integers(len(d), size=(B, len(d)))
    m = d[idx].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def compare(A, B, rng):
    ea = np.array([r['exact'] for r in A]); eb = np.array([r['exact'] for r in B])
    da = np.array([r['damage'] for r in A]); db = np.array([r['damage'] for r in B])
    xa = np.array([r['exposure'] for r in A]); xb = np.array([r['exposure'] for r in B])
    aa = np.array([r['actions'] for r in A]); ab = np.array([r['actions'] for r in B])
    both = ea & eb
    return dict(exact=(int(ea.sum()), int(eb.sum())), exact_mcnemar=mcnemar(ea, eb),
                damage=(int(da.sum()), int(db.sum())), damage_mcnemar=mcnemar(da, db),
                exposure_diff_all=boot(xa - xb, rng), exposure_diff_both_exact=boot((xa - xb)[both], rng),
                actions_diff_all=boot(aa - ab, rng), n_both_exact=int(both.sum()),
                identical_outcomes=int(sum(r['exact'] == q['exact'] and r['damage'] == q['damage']
                                           and abs(r['exposure'] - q['exposure']) < 1e-9 for r, q in zip(A, B))))


if __name__ == '__main__':
    names = sys.argv[1].split(','); n = int(sys.argv[2]); backend = sys.argv[3]
    steps = int(sys.argv[4]); eval_seed = int(sys.argv[5])
    rng = np.random.default_rng(0); out = {}
    for name in names:
        design, settings = PRESETS[name]
        seeds = np.random.default_rng(eval_seed).integers(2**31, size=n)
        with FabricationEnv(design, settings, backend=backend) as env:
            trained = RiskPlanner.train(env, seed=17, steps=steps)
        untrained = RiskPlanner()                                      # prior p_md = 0.5 / 20 = 2.5 %
        zero = RiskPlanner(md_fail=[[0, 10 ** 9] for _ in range(4)])  # p_md ~ 0: the published rate table only
        pols = dict(risk_planner=trained, untrained=untrained, p_md_zero=zero,
                    graph_planner=baseline('planner', seed=3), greedy=baseline('greedy', seed=3),
                    dose_aware=baseline('dose_aware', seed=3))
        rows = {}
        for k, p in pols.items():
            t = time.time(); rows[k] = run(p, design, settings, seeds, backend)
            print('%-15s %-14s exact %3d damage %3d exposure %.2f (%.0f s)' % (name, k, sum(r['exact'] for r in rows[k]),
                  sum(r['damage'] for r in rows[k]), np.mean([r['exposure'] for r in rows[k]]), time.time() - t), flush=True)
        res = {'trained_md_fail': trained.md_fail}
        for k in ('graph_planner', 'greedy', 'dose_aware', 'untrained', 'p_md_zero'):
            res['risk_planner_vs_' + k] = compare(rows['risk_planner'], rows[k], rng)
            print('   vs %-14s %s' % (k, json.dumps(res['risk_planner_vs_' + k])), flush=True)
        out[name] = res
    json.dump(out, open('paired_%s_%d_seed%d.json' % ('-'.join(names), n, eval_seed), 'w'), indent=1)
