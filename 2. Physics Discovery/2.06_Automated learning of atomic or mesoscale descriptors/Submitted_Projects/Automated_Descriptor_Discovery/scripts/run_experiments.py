#!/usr/bin/env python
"""Run all benchmark experiments; writes results/*.json and figures/*.png.

    python scripts/run_experiments.py                # everything (~15-25 min on 16 cores)
    python scripts/run_experiments.py --quick        # reduced sizes (~3-5 min), same code paths
    python scripts/run_experiments.py --only nn nnn  # a subset

Experiments
    nn        w0 recovery on the notebook model (NN only), noise 0.12
    noise     w0 recovery vs image noise
    nnn       (w0, w1) recovery with next-nearest-neighbour interactions
    aniso     (w0, dwx) recovery with x/y anisotropy (symmetry must NOT be imposed)
    discover  calibration of the discovery steps (false positives / power)
    distinguish  pairwise distinguishability d' of parameter values per descriptor
    timing    cost of each descriptor
"""
import argparse, json, os, sys, time

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from isingdesc.inference import Library, make_sample_set, statistical_distance, process_pool   # noqa: E402
from isingdesc.methods import run_method, _Cache, COLORS, LABELS, MARKERS                 # noqa: E402
from isingdesc.discovery import AutoCodebook                                     # noqa: E402
from isingdesc.codebooks import physics_nn_codebook, expert_nnn_codebook         # noqa: E402
from isingdesc.kmeans_baseline import KMeansCodebook                             # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), '..')
RES, FIG = os.path.join(ROOT, 'results'), os.path.join(ROOT, 'figures')
os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({'figure.dpi': 120, 'font.size': 9, 'axes.spines.top': False,
                     'axes.spines.right': False, 'axes.grid': True, 'grid.color': '#e6e6e6',
                     'grid.linewidth': 0.6, 'axes.edgecolor': '#666666', 'text.color': '#191919',
                     'axes.labelcolor': '#191919', 'xtick.color': '#666666', 'ytick.color': '#666666',
                     'legend.frameon': False, 'lines.linewidth': 2})


MC3 = dict(n=48, x_se=(0.4, 0.3, 0.3), sweeps=450, burn=150, sample_every=30)   # 3-species system
AMPS3 = (0.70, 0.975, 1.25)


def _target_job(a):
    params, seed, noise, keep, mc, amps = a
    kw = dict(mc=mc) if mc else {}
    return make_sample_set(params, seed, noise=noise, keep_images=keep, amps=amps, **kw)[-1]   # final MC state


def make_targets(param_list, seeds, noise=0.12, keep_images=True, seed0=900_000, mc=None, amps=None):
    jobs = [(p, seed0 + 97 * i + s, noise, keep_images, mc, amps) for i, p in enumerate(param_list) for s in seeds]
    with process_pool() as ex:
        samples = list(ex.map(_target_job, jobs))
    meta = [(p, s) for p in param_list for s in seeds]
    return samples, meta


OVERRIDE = None          # --methods: run only these methods and merge into existing results


def pick(methods):
    return [m for m in methods if OVERRIDE is None or m in OVERRIDE]


NEURAL_BOX = {'nn': {'w0': (0.0, 1.2)}, 'nnn': {'w0': (0.0, 1.0), 'w1': (-0.3, 0.3)},
              'aniso': {'w0': (0.1, 0.8), 'dwx': (0.0, 0.6)},
              'k3': {'w0': (0.0, 1.2)}, 'k3nnn': {'w0': (0.0, 1.0), 'w1': (-0.3, 0.3)}}
EXTRA = ['auto_pool_img', 'auto_suff_img', 'ce_cv_img', 'pl_img']      # literature estimators and descriptor variants


def neural(family, quick):
    """Train (or load from results/models) the neural soft codebook for a parameter family."""
    from isingdesc.neural import get_or_train
    kw = dict(noise_range=(0.05, 0.5)) if family == 'nn' else {}   # nn model also serves the noise test
    if family.startswith('k3'):
        kw.update(mc=MC3, amps=AMPS3)
    if quick:
        kw.update(n_runs=60, epochs=6)
    path = os.path.join(RES, 'models', f'{family}{"_quick" if quick else ""}.pt')
    print(f'  neural model {family}: ' + ('loading' if os.path.exists(path) else 'training'), path)
    return get_or_train(path, NEURAL_BOX[family], **kw)


def merge_rows(name, rows):
    path = os.path.join(RES, name + '.json')
    if OVERRIDE is None or not os.path.exists(path):
        return rows
    old = json.load(open(path))['rows']
    new_methods = {r['method'] for r in rows}
    return [r for r in old if r['method'] not in new_methods] + rows


def evaluate(methods, targets, meta, lib, names, blocks=False):
    cache = _Cache()
    rows = []
    for (p, seed), t in zip(meta, targets):
        truth = [p[n] for n in names]
        for m in methods:
            t0 = time.time()
            est, info = run_method(m, t, lib, cache, blocks=blocks)
            rows.append(dict(method=m, truth=truth, est=[float(v) for v in est], seed=seed,
                             seconds=time.time() - t0, **info))
    return rows


def summarize(rows, names):
    out = {}
    for m in dict.fromkeys(r['method'] for r in rows):
        R = [r for r in rows if r['method'] == m]
        err = np.array([np.subtract(r['est'], r['truth']) for r in R])
        out[m] = {n: dict(rmse=float(np.sqrt((err[:, j] ** 2).mean())), bias=float(err[:, j].mean()),
                          mae=float(np.abs(err[:, j]).mean())) for j, n in enumerate(names)}
        if 'stderr' in R[0]:
            se = np.array([r['stderr'] for r in R])
            out[m]['coverage_2se'] = float((np.abs(err) <= 2 * se + 1e-12).all(1).mean())
            out[m]['mean_stderr'] = se.mean(0).tolist()
        if 'n_bins' in R[0]:
            vals, cnt = np.unique([r['n_bins'] for r in R], return_counts=True)
            out[m]['n_bins'] = {int(v): int(c) for v, c in zip(vals, cnt)}
    return out


def save(name, obj):
    with open(os.path.join(RES, name + '.json'), 'w') as f:
        json.dump(obj, f, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))


SCATTER = ['physics12_img', 'expert102_img', 'auto_suff_img', 'nn_codebook', 'pl_img']   # keep scatter plots readable


def scatter_truth_vs_est(rows, names, fname, title):
    present = set(r['method'] for r in rows)
    methods = [m for m in SCATTER if m in present]
    fig, axes = plt.subplots(1, len(names), figsize=(4.6 * len(names), 4.0), squeeze=False)
    for j, (ax, n) in enumerate(zip(axes[0], names)):
        allv = [r['truth'][j] for r in rows]
        lo, hi = min(allv) - 0.1, max(allv) + 0.1
        ax.plot([lo, hi], [lo, hi], color='#9c9c9c', lw=1, ls='--', zorder=0)
        for k, m in enumerate(methods):
            R = [r for r in rows if r['method'] == m]
            tr = np.array([r['truth'][j] for r in R]); es = np.array([r['est'][j] for r in R])
            off = (k - (len(methods) - 1) / 2) * 0.012 * (hi - lo)
            rmse = np.sqrt(((es - tr) ** 2).mean())
            ax.scatter(tr + off, es, s=26, color=COLORS[m], marker=MARKERS[m], edgecolor='white', linewidth=0.8,
                       label=f'{LABELS[m]}  (RMSE {rmse:.3f})', zorder=3)
        ax.set(xlabel=f'true {n} ($k_BT$)', ylabel=f'estimated {n} ($k_BT$)', xlim=(lo, hi))
        ax.legend(fontsize=7, loc='best', framealpha=0.85, frameon=True, edgecolor='none')
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname)); plt.close(fig)


LS = {'physics12_true': (0, (4, 2)), 'physics12_img': (0, (1.5, 1.5))}   # dashed baselines stay visible


def plot_noise(out):
    noises = [float(n) for n in out]
    keys = list(out)
    methods = list(out[keys[0]]['summary'])
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for m in methods:
        ax[0].plot(noises, [out[k]['summary'][m]['w0']['rmse'] for k in keys], ls=LS.get(m, '-'),
                   marker=MARKERS[m], color=COLORS[m], label=LABELS[m], ms=5)
    ax[0].set(xlabel='image noise $\\sigma$', ylabel='RMSE of $w_0$ ($k_BT$)', title='parameter error vs noise')
    ax[0].legend(fontsize=7.5)
    ax[1].plot(noises, [100 * (1 - out[k]['site_accuracy']) for k in keys], 'o-', color='#191919', ms=5)
    ax[1].set(xlabel='image noise $\\sigma$', ylabel='mis-classified sites (%)', title='unsupervised species detection')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'noise.png')); plt.close(fig)


def plot_distinguish(ws, out):
    ws = np.asarray(ws, float)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, v in out.items():
        axes[0].plot((ws[:-1] + ws[1:]) / 2, v['dprime_adjacent'], ls=LS.get(m, '-'), marker=MARKERS[m],
                     color=COLORS[m], label=LABELS[m], ms=5)
    axes[0].axhline(2, color='#9c9c9c', lw=1, ls='--')
    axes[0].text(0.02, 2.15, "d' = 2", color='#666666', fontsize=8)
    axes[0].set(xlabel='$w_0$ (midpoint of pair, $\\Delta w_0 = 0.1$)', ylabel="distinguishability d'",
                title="separating $w_0$ from $w_0+0.1$ (one 48x48 image each)")
    axes[0].legend(fontsize=7.5)
    im = axes[1].imshow(np.asarray(out['auto_img']['dprime_matrix']), cmap='Blues', origin='lower',
                        extent=[ws[0] - 0.05, ws[-1] + 0.05, ws[0] - 0.05, ws[-1] + 0.05])
    axes[1].grid(False)
    axes[1].set(xlabel='$w_0$', ylabel='$w_0$', title="auto codebook: pairwise d'")
    fig.colorbar(im, ax=axes[1], fraction=0.046)
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'distinguishability.png')); plt.close(fig)


def plot_summary():
    """One panel per test: RMSE of each method (small multiples, shared colours)."""
    L = lambda n: json.load(open(os.path.join(RES, n + '.json')))
    panels = []
    if os.path.exists(os.path.join(RES, 'nn.json')):
        panels.append(('NN model: $w_0$', L('nn')['summary'], 'w0'))
    if os.path.exists(os.path.join(RES, 'noise.json')):
        N = L('noise')['by_noise']; panels.append(('noise $\\sigma$=0.5: $w_0$', N[list(N)[-1]]['summary'], 'w0'))
    for k, t in [('nnn', 'NN+NNN'), ('aniso', 'anisotropic')]:
        if os.path.exists(os.path.join(RES, k + '.json')):
            S = L(k)['summary']; p2 = 'w1' if k == 'nnn' else 'dwx'
            panels += [(f'{t}: $w_0$', S, 'w0'), (f'{t}: ' + ('$w_1$' if k == 'nnn' else '$\\delta w_x$'), S, p2)]
    if os.path.exists(os.path.join(RES, 'k3.json')):
        panels.append(('3 species, NN: $w_0$', L('k3')['summary'], 'w0'))
    if os.path.exists(os.path.join(RES, 'k3nnn.json')):
        S = L('k3nnn')['summary']
        panels += [('3 species, NN+NNN: $w_0$', S, 'w0'), ('3 species, NN+NNN: $w_1$', S, 'w1')]
    order = ['physics12_img', 'kmeans12_img', 'expert102_img', 'auto_img', 'auto_ms_img', 'auto_pool_img',
             'auto_suff_img', 'ce_cv_img', 'pl_img', 'nn_direct', 'nn_codebook']
    ncol = 5
    nrow = -(-len(panels) // ncol)
    fig, axes = plt.subplots(nrow, ncol, figsize=(3.0 * ncol, 4.2 * nrow), sharey=True, squeeze=False)
    axes = axes.ravel()
    for ax in axes[len(panels):]:
        ax.axis('off')
    for ax, (title, S, q) in zip(axes, panels):
        ms = [m for m in order if m in S]
        y = [order.index(m) for m in ms]
        v = [S[m][q]['rmse'] for m in ms]
        best = min(v)
        ax.barh(y, v, color=[COLORS[m] for m in ms], height=0.7, edgecolor='white', linewidth=2)
        for yi, vi in zip(y, v):
            ax.text(vi, yi, f' {vi:.3f}', va='center', fontsize=7, color='#191919',
                    weight='bold' if vi == best else 'normal')
        ax.set_title(title, fontsize=9); ax.set_xlim(0, max(v) * 1.5); ax.grid(axis='y', visible=False)
        ax.set_xlabel('RMSE ($k_BT$)', fontsize=8)
    for r in range(nrow):
        a = axes[r * ncol]
        a.set_yticks(range(len(order))); a.set_yticklabels([LABELS[m] for m in order], fontsize=8)
    axes[0].invert_yaxis()
    fig.suptitle('Error of the estimated parameters (lower is better; best value in bold; empty row = method not run on that test)')
    fig.tight_layout(); fig.savefig(os.path.join(FIG, 'summary_rmse.png')); plt.close(fig)


def replot():
    """Regenerate every benchmark figure from results/*.json (no simulation)."""
    L = lambda n: json.load(open(os.path.join(RES, n + '.json')))
    titles = {'nn': (['w0'], 'nn_recovery.png', 'Nearest-neighbour model: recovery of $w_0$ (noise 0.12)'),
              'nnn': (['w0', 'w1'], 'nnn_recovery.png', 'NN + NNN model: joint recovery of $w_0$ and $w_1$ (noise 0.12)'),
              'aniso': (['w0', 'dwx'], 'aniso_recovery.png',
                        'Anisotropic model ($w_x = w_0 + \\delta w_x$, $w_y = w_0$): recovery'),
              'k3': (['w0'], 'k3_recovery.png', 'Three species, NN model: recovery of $w_0$'),
              'k3nnn': (['w0', 'w1'], 'k3nnn_recovery.png', 'Three species, NN + NNN model: recovery')}
    for k, (names, fn, title) in titles.items():
        if os.path.exists(os.path.join(RES, k + '.json')):
            scatter_truth_vs_est(L(k)['rows'], names, fn, title)
    if os.path.exists(os.path.join(RES, 'noise.json')):
        plot_noise(L('noise')['by_noise'])
    if os.path.exists(os.path.join(RES, 'distinguish.json')):
        d = L('distinguish'); plot_distinguish(d['ws'], d['results'])
    plot_summary()


# ------------------------------------------------------------------ experiments

def exp_nn(q):
    grid = np.linspace(0, 1.2, 13 if q else 25)
    lib = Library(grid, ('w0',), n_runs=1 if q else 2, seed=1).build()
    truths = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
    targets, meta = make_targets([dict(w0=w) for w in truths], range(2 if q else 4))
    methods = pick(['physics12_true', 'physics12_img', 'kmeans12_img', 'auto_img', 'nn_direct', 'nn_codebook'] + EXTRA)
    if any(m.startswith('nn_') for m in methods):
        lib.neural = neural('nn', q)
    rows = merge_rows('nn', evaluate(methods, targets, meta, lib, ['w0'], blocks=True))
    summ = summarize(rows, ['w0'])
    save('nn', dict(summary=summ, rows=rows, grid=grid))
    scatter_truth_vs_est(rows, ['w0'], 'nn_recovery.png',
                         'Nearest-neighbour model: recovery of $w_0$ (noise 0.12)')
    return summ


def exp_noise(q):
    noises = [0.05, 0.12, 0.2, 0.3, 0.4, 0.5]
    truths = [0.3, 0.55, 0.8]
    methods = pick(['physics12_true', 'physics12_img', 'kmeans12_img', 'auto_img', 'nn_direct', 'nn_codebook'] + EXTRA)
    net = neural('nn', q) if any(m.startswith('nn_') for m in methods) else None
    out, allrows = {}, []
    for nz in noises:
        lib = Library(np.linspace(0, 1.2, 13), ('w0',), n_runs=1 if q else 2, seed=2, noise=nz).build()
        lib.neural = net
        targets, meta = make_targets([dict(w0=w) for w in truths], range(2 if q else 3), noise=nz)
        rows = evaluate(methods, targets, meta, lib, ['w0'])
        acc = [float((t['det'] == t['true']).mean()) for t in targets]
        for r in rows:
            r['noise'] = nz
        allrows += rows
        out[nz] = dict(site_accuracy=float(np.mean(acc)))
        print(f'  noise {nz}: site accuracy {np.mean(acc):.4f}', {m: round(v['w0']['rmse'], 3) for m, v in summarize(rows, ['w0']).items()})
        del lib
    allrows = merge_rows('noise', allrows)
    for nz in noises:
        out[nz]['summary'] = summarize([r for r in allrows if r['noise'] == nz], ['w0'])
    save('noise', dict(by_noise=out, rows=allrows))
    plot_noise(out)
    return {n: {m: v['w0']['rmse'] for m, v in out[n]['summary'].items()} for n in noises}


def exp_nnn(q):
    g0, g1 = np.linspace(0, 1.0, 11), np.linspace(-0.3, 0.3, 7)
    grid = np.array([(a, b) for a in g0 for b in g1])
    lib = Library(grid, ('w0', 'w1'), n_runs=1 if q else 2, seed=3).build()
    truths = [(0.3, 0.2), (0.5, -0.2), (0.4, 0.1), (0.6, 0.0), (0.2, -0.1), (0.35, -0.25),
              (0.25, 0.25), (0.7, -0.1)]
    targets, meta = make_targets([dict(w0=a, w1=b) for a, b in truths], range(2 if q else 3))
    methods = pick(['physics12_img', 'expert102_img', 'kmeans12_img', 'auto_img', 'auto_ms_img',
                    'nn_direct', 'nn_codebook'] + EXTRA)
    if any(m.startswith('nn_') for m in methods):
        lib.neural = neural('nnn', q)
    rows = merge_rows('nnn', evaluate(methods, targets, meta, lib, ['w0', 'w1']))
    summ = summarize(rows, ['w0', 'w1'])
    save('nnn', dict(summary=summ, rows=rows))
    scatter_truth_vs_est(rows, ['w0', 'w1'], 'nnn_recovery.png',
                         'NN + NNN model: joint recovery of $w_0$ and $w_1$ (noise 0.12)')
    return summ


def exp_aniso(q):
    g0, g1 = np.linspace(0.1, 0.8, 8), np.linspace(0, 0.6, 7)
    grid = np.array([(a, b) for a in g0 for b in g1])
    lib = Library(grid, ('w0', 'dwx'), n_runs=1 if q else 2, seed=4).build()
    truths = [(0.3, 0.4), (0.4, 0.2), (0.5, 0.3), (0.3, 0.0), (0.2, 0.5), (0.45, 0.5)]
    targets, meta = make_targets([dict(w0=a, dwx=b) for a, b in truths], range(2 if q else 3))
    methods = pick(['physics12_img', 'auto_img', 'auto_ms_img', 'nn_direct', 'nn_codebook'] + EXTRA)
    if any(m.startswith('nn_') for m in methods):
        lib.neural = neural('aniso', q)
    rows = merge_rows('aniso', evaluate(methods, targets, meta, lib, ['w0', 'dwx']))
    summ = summarize(rows, ['w0', 'dwx'])
    save('aniso', dict(summary=summ, rows=rows))
    scatter_truth_vs_est(rows, ['w0', 'dwx'], 'aniso_recovery.png',
                         'Anisotropic model ($w_x = w_0 + \\delta w_x$, $w_y = w_0$): recovery')
    return summ


def exp_k3(q):
    """Three species (fractions 0.4/0.3/0.3, peak heights 0.70/0.975/1.25), NN Potts lattice gas."""
    grid = np.linspace(0, 1.2, 13 if q else 25)
    lib = Library(grid, ('w0',), n_runs=1 if q else 2, seed=5, mc=MC3, amps=AMPS3).build()
    truths = [0.1, 0.25, 0.4, 0.55, 0.7, 0.85, 1.0]
    targets, meta = make_targets([dict(w0=w) for w in truths], range(2 if q else 4), mc=MC3, amps=AMPS3,
                                 seed0=950_000)
    methods = pick(['physics12_true', 'physics12_img', 'auto_img', 'nn_direct', 'nn_codebook'] + EXTRA)
    if any(m.startswith('nn_') for m in methods):
        lib.neural = neural('k3', q)
    rows = merge_rows('k3', evaluate(methods, targets, meta, lib, ['w0']))
    acc = float(np.mean([(t['det'] == t['true']).mean() for t in targets]))
    summ = summarize(rows, ['w0'])
    save('k3', dict(summary=summ, rows=rows, site_accuracy=acc))
    scatter_truth_vs_est(rows, ['w0'], 'k3_recovery.png', 'Three species, NN model: recovery of $w_0$ (noise 0.12)')
    return summ


def exp_k3nnn(q):
    g0, g1 = np.linspace(0, 1.0, 11), np.linspace(-0.3, 0.3, 7)
    grid = np.array([(a, b) for a in g0 for b in g1])
    lib = Library(grid, ('w0', 'w1'), n_runs=1 if q else 2, seed=6, mc=MC3, amps=AMPS3).build()
    truths = [(0.3, 0.2), (0.5, -0.2), (0.4, 0.1), (0.6, 0.0), (0.2, -0.1), (0.35, -0.25), (0.25, 0.25), (0.7, -0.1)]
    targets, meta = make_targets([dict(w0=a, w1=b) for a, b in truths], range(2 if q else 3), mc=MC3, amps=AMPS3,
                                 seed0=960_000)
    methods = pick(['physics12_img', 'expert102_img', 'auto_img', 'nn_direct', 'nn_codebook'] + EXTRA)
    if any(m.startswith('nn_') for m in methods):
        lib.neural = neural('k3nnn', q)
    rows = merge_rows('k3nnn', evaluate(methods, targets, meta, lib, ['w0', 'w1']))
    summ = summarize(rows, ['w0', 'w1'])
    save('k3nnn', dict(summary=summ, rows=rows))
    scatter_truth_vs_est(rows, ['w0', 'w1'], 'k3nnn_recovery.png',
                         'Three species, NN + NNN model: recovery of $w_0$ and $w_1$')
    return summ


def _disc_job(a):
    params, seed = a
    t = make_sample_set(params, seed, keep_images=False)[-1]
    ac = AutoCodebook(); cb = ac.fit(t['det'])
    return dict(params=params, n_offsets=len(cb.offsets), group=len(ac.group_), n_bins=cb.n_bins,
                offsets=[list(o) for o in cb.offsets])


def exp_discover(q):
    cases = {'NN w0=0.2': dict(w0=0.2), 'NN w0=0.4': dict(w0=0.4), 'NN w0=0.55': dict(w0=0.55),
             'NN w0=0.8': dict(w0=0.8), 'NN w0=1.0': dict(w0=1.0),
             'NNN w0=0.4 w1=+0.15': dict(w0=0.4, w1=0.15), 'NNN w0=0.4 w1=+0.3': dict(w0=0.4, w1=0.3),
             'NNN w0=0.5 w1=-0.15': dict(w0=0.5, w1=-0.15), 'NNN w0=0.5 w1=-0.3': dict(w0=0.5, w1=-0.3),
             'aniso w0=0.4 dwx=0.2': dict(w0=0.4, dwx=0.2), 'aniso w0=0.4 dwx=0.4': dict(w0=0.4, dwx=0.4),
             'aniso w0=0.3 dwx=0.6': dict(w0=0.3, dwx=0.6)}
    n = 8 if q else 20
    jobs = [(p, 700_000 + 31 * i + s) for i, p in enumerate(cases.values()) for s in range(n)]
    with process_pool() as ex:
        res = list(ex.map(_disc_job, jobs))
    out = {}
    for i, (name, p) in enumerate(cases.items()):
        R = res[i * n:(i + 1) * n]
        kinds = {}
        for r in R:
            key = f"{r['n_offsets']} nbrs / |G|={r['group']} / {r['n_bins']} bins"
            kinds[key] = kinds.get(key, 0) + 1
        out[name] = dict(n=n, outcomes=dict(sorted(kinds.items(), key=lambda kv: -kv[1])))
        print(f'  {name:24s}', out[name]['outcomes'])
    save('discover', out)
    return out


def exp_distinguish(q):
    ws = np.round(np.arange(0.0, 1.01, 0.1), 2)
    reps = 4 if q else 8
    targets, meta = make_targets([dict(w0=w) for w in ws], range(reps), seed0=500_000)
    ref = make_sample_set(dict(w0=0.55), 123_456)[-1]
    ac = AutoCodebook(); auto_cb = ac.fit(ref['det'])
    km = KMeansCodebook(12).fit(ref['image'])
    phys = physics_nn_codebook()
    desc = {'physics12_true': lambda t: phys.histogram(t['true']),
            'physics12_img': lambda t: phys.histogram(t['det']),
            'kmeans12_img': lambda t: km.histogram(t['image']),
            'auto_img': lambda t: auto_cb.histogram(t['det'])}
    net = neural('nn', q)
    desc['nn_codebook'] = lambda t: net.histogram(t['image'].astype(float))
    desc = {m: f for m, f in desc.items() if OVERRIDE is None or m in OVERRIDE}
    out = {}
    path = os.path.join(RES, 'distinguish.json')
    if OVERRIDE is not None and os.path.exists(path):
        out = {m: v for m, v in json.load(open(path))['results'].items() if m not in desc}
    for m, f in desc.items():
        H = np.array([f(t) for t in targets]).reshape(len(ws), reps, -1)
        D = np.zeros((len(ws), len(ws)))
        within = []
        for a in range(len(ws)):
            within += [statistical_distance(H[a, i], H[a, j]) for i in range(reps) for j in range(i + 1, reps)]
        sw = np.std(within); mw = np.mean(within)
        for a in range(len(ws)):
            for b in range(len(ws)):
                betw = [statistical_distance(H[a, i], H[b, j]) for i in range(reps) for j in range(reps)]
                D[a, b] = (np.mean(betw) - mw) / sw if a != b else 0.0
        adj = [D[a, a + 1] for a in range(len(ws) - 1)]
        out[m] = dict(dprime_adjacent=adj, dprime_matrix=D, mean_adjacent=float(np.mean(adj)))
    plot_distinguish(ws, out)
    save('distinguish', dict(ws=ws, results=out))
    return {m: v['mean_adjacent'] for m, v in out.items()}


def exp_timing(q):
    t = make_sample_set(dict(w0=0.55), 42)[-1]
    from isingdesc.lattice import image_to_lattice
    out = {}
    T = lambda f, n=5: (lambda t0: (f(), (time.time() - t0) / 1)[1])(time.time())
    img = t['image'].astype(float)
    out['detect_lattice+species (s)'] = np.mean([T(lambda: image_to_lattice(img)) for _ in range(3)])
    out['auto codebook learn (s)'] = np.mean([T(lambda: AutoCodebook().fit(t['det'])) for _ in range(3)])
    cb = AutoCodebook().fit(t['det'])
    out['auto histogram (s)'] = np.mean([T(lambda: cb.histogram(t['det'])) for _ in range(20)])
    out['kmeans learn (s)'] = np.mean([T(lambda: KMeansCodebook(12).fit(img)) for _ in range(2)])
    km = KMeansCodebook(12).fit(img)
    out['kmeans histogram (s)'] = np.mean([T(lambda: km.histogram(img)) for _ in range(5)])
    from isingdesc.simulate import kawasaki_mc
    out['MC run 48x48, 450 sweeps (s)'] = np.mean([T(lambda: kawasaki_mc(w0=0.55, seed=s)) for s in range(3)])
    save('timing', out)
    return out


EXPS = dict(nn=exp_nn, noise=exp_noise, nnn=exp_nnn, aniso=exp_aniso, k3=exp_k3, k3nnn=exp_k3nnn, discover=exp_discover,
            distinguish=exp_distinguish, timing=exp_timing)

if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--only', nargs='*', default=list(EXPS))
    ap.add_argument('--replot', action='store_true', help='only redraw figures from results/*.json')
    ap.add_argument('--methods', nargs='*', default=None,
                    help='run only these methods and merge them into existing results/*.json')
    a = ap.parse_args()
    OVERRIDE = a.methods
    if a.quick:                      # never mix reduced-size runs into the reported results
        RES, FIG = os.path.join(ROOT, 'results_quick'), os.path.join(ROOT, 'figures_quick')
        os.makedirs(RES, exist_ok=True); os.makedirs(FIG, exist_ok=True)
    if a.replot:
        replot(); sys.exit()
    for name in a.only:
        t0 = time.time()
        print(f'== {name}')
        r = EXPS[name](a.quick)
        print(json.dumps(r, indent=1, default=lambda o: o.tolist() if hasattr(o, 'tolist') else str(o))[:3000])
        print(f'   ({time.time() - t0:.0f} s)')
