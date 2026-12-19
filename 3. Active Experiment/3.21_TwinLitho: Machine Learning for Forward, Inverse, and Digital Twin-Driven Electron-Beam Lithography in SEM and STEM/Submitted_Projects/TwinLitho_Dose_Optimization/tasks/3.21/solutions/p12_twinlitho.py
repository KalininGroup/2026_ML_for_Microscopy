"""P12: TwinLitho 3.21, differentiable inverse lithography (ILT) vs the notebook baselines.

Simulator, layouts and metrics are exec'd verbatim from the challenge notebook (cell 3),
so nothing in the scorer is re-implemented. Splits are the notebook's:
  held-out = lines/dots/rings seeds 100-103, bowties 200-207, process shift = dx=4 gain=0.87 core=1.35.
Methods (all plan on the NOMINAL twin only):
  ilt      : L-BFGS-B on a soft-IoU loss through the sigmoid resist (steepness continuation),
             bounds [0, cap], best iterate picked by hard IoU on the nominal twin.
  rilt     : same loss averaged over an a-priori process ensemble (drift +-2 px, gain 0.9-1.1,
             core x0.85-1.25). The public shift is NOT in the ensemble (dx=4 lies outside).
  mlp      : sklearn MLP on multiscale target features, trained on ilt labels of the 36 train
             layouts (lines/dots/rings seeds 0-11), optionally + ilt refine (few L-BFGS iters).
Also scored on 6 fresh hidden processes (seeded, never used in design) for the robustness claim.
Usage: python p12_twinlitho.py [--methods ilt,rilt,mlp] [--quick]
"""
import argparse, json, sys, time
from dataclasses import replace
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.ndimage import convolve1d, distance_transform_edt, gaussian_filter
from scipy.special import expit

HERE = Path(__file__).resolve().parent
nb = json.loads((HERE / 'out_twinlitho' / 'TwinLitho_Challenge.ipynb').read_text())
code = [''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code']
G = {}
exec(code[1], G)  # cell 3: Process, PRESETS, TwinLitho, geometry, metrics
Process, TwinLitho, geometry, metrics = G['Process'], G['TwinLitho'], G['geometry'], G['metrics']
SIZE = 80
process = replace(G['PRESETS']['SEM', 'PMMA/Si'], dx=2, dy=-1)   # notebook cell 4
twin = TwinLitho(process)
shifted = TwinLitho(replace(process, dx=4, dy=0, gain=0.87, core=1.35))  # notebook cell 18
train_cases = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(12)]
test_cases = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(100, 104)]
unseen_cases = [('bowtie', s) for s in range(200, 208)]
CAP = process.cap


def hard_iou(model, dose, mask):
    return metrics(model.forward(dose) >= 1, mask, model.process.pitch)['IoU']


def soft_loss(dose_flat, models, weights, mask, k, lam):
    """Mean over models of (1 - soft IoU) + lam*mean dose; returns value and gradient."""
    d = dose_flat.reshape(mask.shape)
    tot, grad = 0.0, np.zeros_like(d)
    for m, w in zip(models, weights):
        e = m.forward(d)
        p = expit(k * (e - 1))
        inter = (p * mask).sum()
        union = (p + mask - p * mask).sum() + 1e-6
        iou = inter / union
        dI_dp = (mask * union - inter * (1 - mask)) / union**2
        g_e = -dI_dp * k * p * (1 - p)
        tot += w * (1 - iou)
        grad += w * m.adjoint(g_e)
    tot += lam * d.mean()
    grad += lam / d.size
    return tot, grad.ravel()


def ilt(mask, models=None, weights=None, init=None, ks=(8, 16, 32, 64), iters=60, lam=0.02,
        select=None):
    models = models or [twin]
    weights = weights if weights is not None else np.full(len(models), 1 / len(models))
    select = select or (lambda d: np.mean([hard_iou(m, d, mask) for m in models]))
    d = np.clip(1.6 * mask if init is None else init, 0, CAP)
    best, best_s = d.copy(), select(d)
    for k in ks:
        r = minimize(soft_loss, d.ravel(), args=(models, weights, mask, k, lam), jac=True,
                     method='L-BFGS-B', bounds=[(0, CAP)] * d.size,
                     options=dict(maxiter=iters))
        d = r.x.reshape(mask.shape)
        s = select(d)
        if s >= best_s:
            best, best_s = d.copy(), s
    return best


def ensemble(rng=None):
    """A-priori robustness ensemble (fixed grid, chosen before looking at any shifted score)."""
    out = [twin]
    for dx, dy, gain, core in [(2, 0, 1.0, 1.1), (-2, 0, 1.0, 1.1), (0, 2, 1.0, 1.1), (0, -2, 1.0, 1.1),
                               (0, 0, 0.9, 1.1), (0, 0, 1.1, 1.1), (0, 0, 1.0, 0.935), (0, 0, 1.0, 1.375)]:
        p = replace(process, dx=process.dx + dx, dy=process.dy + dy, gain=gain, core=core)
        out.append(TwinLitho(p))
    return out


def hidden_processes(n=6, seed=777):
    """Fresh hidden shifts, never used for design: drift +-4 px, gain 0.8-1.1, core 1.0-1.5 nm."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        out.append(TwinLitho(replace(process, dx=int(rng.integers(-4, 5)), dy=int(rng.integers(-4, 5)),
                                     gain=float(rng.uniform(0.8, 1.1)), core=float(rng.uniform(1.0, 1.5)))))
    return out


# ---------- ML: amortized dose predictor ----------
SIGMAS = (0.5, 1, 2, 3, 5, 8, 13, 20)


def feats(mask):
    f = [mask]
    for s in SIGMAS:
        f.append(gaussian_filter(mask, s, mode='constant'))
    din = distance_transform_edt(mask)
    dout = distance_transform_edt(1 - mask)
    f += [np.minimum(din, 10) / 10, np.minimum(dout, 10) / 10]
    return np.stack(f, -1).reshape(-1, len(f))


def train_mlp(labels_by_case, seed=0):
    from sklearn.neural_network import MLPRegressor
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for (fam, s), lab in labels_by_case.items():
        mask = geometry(fam, s, SIZE, process.pitch)
        x = feats(mask)
        keep = rng.choice(mask.size, 2500, replace=False)
        xs.append(x[keep]); ys.append(lab.ravel()[keep])
    X, Y = np.concatenate(xs), np.concatenate(ys)
    m = MLPRegressor(hidden_layer_sizes=(64, 64), max_iter=300, random_state=seed, early_stopping=True)
    m.fit(X, Y)
    return m


def run(methods, quick=False, tag='all'):
    ens = ensemble()
    hidden = hidden_processes()
    planners = {}
    planners['Uniform'] = lambda m: 1.6 * m
    planners['Physics 35'] = lambda m: twin.inverse(m)[0]
    if 'ilt' in methods:
        planners['ILT softIoU'] = lambda m: ilt(m)
    if 'rilt' in methods:
        planners['Robust ILT'] = lambda m: ilt(m, models=ens, init=ilt(m), ks=(16, 32, 64), iters=40)
    if 'mlp' in methods:
        t0 = time.perf_counter()
        labels = {c: ilt(geometry(*c, SIZE, process.pitch)) for c in train_cases}
        mlp = train_mlp(labels)
        print(f'MLP training incl. ILT labels: {time.perf_counter()-t0:.1f} s', flush=True)
        pred = lambda m: np.clip(mlp.predict(feats(m)).reshape(m.shape), 0, CAP)
        planners['MLP (ILT labels)'] = pred
        planners['MLP + ILT 15'] = lambda m: ilt(m, init=pred(m), ks=(32, 64), iters=8)
    splits = {'Held-out layouts': (test_cases, [twin]),
              'Unseen bowties': (unseen_cases, [twin]),
              'Process shift': (test_cases, [shifted]),
              'Hidden shifts x6': (test_cases, hidden)}
    if quick:
        splits = {k: (v[0][:4], v[1]) for k, v in splits.items()}
    cache = {}
    rows = []
    for split, (cases, evaluators) in splits.items():
        for fam, s in cases:
            mask = geometry(fam, s, SIZE, process.pitch)
            for name, plan in planners.items():
                key = (fam, s, name)
                if key not in cache:
                    t = time.perf_counter(); dose = plan(mask); ms = 1e3 * (time.perf_counter() - t)
                    assert np.isfinite(dose).all() and dose.min() >= 0 and dose.max() <= CAP + 1e-9
                    cache[key] = (dose, ms)
                dose, ms = cache[key]
                sc = [metrics(ev.forward(dose) >= 1, mask, ev.process.pitch) for ev in evaluators]
                rows.append(dict(split=split, family=fam, seed=s, method=name, ms=ms,
                                 IoU=float(np.mean([x['IoU'] for x in sc])),
                                 Dice=float(np.mean([x['Dice'] for x in sc])),
                                 edge=[x['edge_nm'] for x in sc], mean_dose=float(dose.mean())))
    summary = {}
    for split in splits:
        print(f'\n{split}')
        for name in planners:
            d = [r for r in rows if r['split'] == split and r['method'] == name]
            e = np.array([x for r in d for x in r['edge']]); v = e[np.isfinite(e)]
            iou = float(np.mean([r['IoU'] for r in d]))
            summary[(split, name)] = iou
            print(f"{name:18} IoU {iou:.3f}  Dice {np.mean([r['Dice'] for r in d]):.3f}  "
                  f"edge {v.mean() if len(v) else float('nan'):.2f} nm  missing {len(e)-len(v)}/{len(e)}  "
                  f"time {np.mean([r['ms'] for r in d]):.1f} ms  dose {np.mean([r['mean_dose'] for r in d]):.3f}")
    out = HERE / 'out_p12'
    out.mkdir(exist_ok=True)
    (out / f'twinlitho_rows_{tag}.json').write_text(json.dumps(rows, default=float))
    # save doses for the figure script
    np.savez_compressed(out / f'twinlitho_doses_{tag}.npz',
                        **{f'{f}_{s}_{n}'.replace(' ', '_'): v[0] for (f, s, n), v in cache.items()})
    return summary


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--methods', default='ilt,rilt,mlp')
    ap.add_argument('--quick', action='store_true')
    a = ap.parse_args()
    run(a.methods.split(','), a.quick, a.methods.replace(',', '_'))
