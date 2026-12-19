"""Within one run, how much is predictable, and from what?

Cross-run numbers hide the answer: if each run forms its own taste, content
features predict inside a run and transfer to nothing. This script scores
content-only, history-only, slot-only and the full set by 5-fold cross-validated
top-1 accuracy inside each run, and measures how the content weights compare
between runs.
"""
import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import clogit as CL
import common as C

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = os.path.join(ROOT, 'results')
F = C.USED_FEATURES
GPT = ['gpt_decision_trace_0', 'gpt_decision_trace_1', 'gpt_decision_trace_2']
GROUPS = {'content10': [F.index(f) for f in F if f in C.PATCH_FEATURES],
          'history3': [F.index(f) for f in ['dist_prev', 'dist_min_hist', 'dist_center']],
          'slot2': [F.index(f) for f in ['slot_index', 'slot_center']],
          'all12': list(range(len(F)))}


def main():
    d = np.load(os.path.join(RES, 'features.npz'))
    Xs = {n: C.sel(d[n + '_X']) for n in C.TRACES}
    ys = {n: d[n + '_y'] for n in C.TRACES}
    out = {'note': 'five-fold CV top-1 accuracy inside each run, n=100 decisions per run',
           'per_run': {}, 'weights': {}}
    W = {}
    for g in GPT:
        Z, _ = CL.standardise(Xs[g], [])
        r = {}
        for nm, ix in GROUPS.items():
            best, blam = -1, None
            for lam in (0.1, 1.0, 10.0):
                s = CL.cv_accuracy(Z[:, :, ix], ys[g], lam)
                if s > best:
                    best, blam = s, lam
            r[nm] = {'cv_acc': best, 'lam': blam, 'n': 100,
                     'ci': CL.wilson(int(round(best * 100)), 100)}
        out['per_run'][g] = r
        w = CL.fit(Z, ys[g], 1.0)
        W[g] = w
        out['weights'][g] = {F[i]: float(w[i]) for i in range(len(F))}
    # do the content tastes agree between runs?
    cix = GROUPS['content10']
    cos = {}
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = W[GPT[i]][cix], W[GPT[j]][cix]
            cos['%s|%s' % (GPT[i], GPT[j])] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    out['content_weight_cosine_between_runs'] = cos
    # and the history weights?
    hix = GROUPS['history3']
    cosh = {}
    for i in range(3):
        for j in range(i + 1, 3):
            a, b = W[GPT[i]][hix], W[GPT[j]][hix]
            cosh['%s|%s' % (GPT[i], GPT[j])] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))
    out['history_weight_cosine_between_runs'] = cosh
    with open(os.path.join(RES, 'within_run.json'), 'w') as f:
        json.dump(out, f, indent=1)
    for g in GPT:
        print(g, {k: round(v['cv_acc'], 3) for k, v in out['per_run'][g].items()})
    print('content weight cosine between runs:', {k: round(v, 2) for k, v in cos.items()})
    print('history weight cosine between runs:', {k: round(v, 2) for k, v in cosh.items()})


main()
