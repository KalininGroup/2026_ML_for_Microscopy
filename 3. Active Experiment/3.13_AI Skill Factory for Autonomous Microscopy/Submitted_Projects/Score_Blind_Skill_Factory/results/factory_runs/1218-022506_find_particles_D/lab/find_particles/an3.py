import pickle, numpy as np
rows = pickle.load(open('results/factory_runs/1218-022506_find_particles_D/lab/find_particles/rows.pkl', 'rb'))
R = [r for r in rows if r[1] == 'MgO']
dA = np.array([r[9] for r in R])


def score(est, win):
    tp = fp = fn = 0
    for r, e in zip(R, est):
        t = win[0] <= r[3] <= win[1]
        p = bool(r[7]) and win[0] <= e <= win[1]
        tp += t and p; fp += (not t) and p; fn += t and not p
    pr = tp / max(tp + fp, 1); rc = tp / max(tp + fn, 1)
    return round(pr, 2), round(rc, 2), round(2 * pr * rc / max(pr + rc, 1e-9), 2)


for name, f in (('0.72dA', lambda a: 0.72 * a), ('0.8dA', lambda a: 0.8 * a), ('0.6dA', lambda a: 0.6 * a),
                ('(dA-21)/.91', lambda a: (a - 21) / 0.91), ('(dA-26)/.8', lambda a: (a - 26) / 0.8),
                ('dA-15', lambda a: a - 15), ('dA-20', lambda a: a - 20)):
    est = f(dA)
    print(name, [score(est, w) for w in ((40, 120), (20, 60), (10, 30))])
