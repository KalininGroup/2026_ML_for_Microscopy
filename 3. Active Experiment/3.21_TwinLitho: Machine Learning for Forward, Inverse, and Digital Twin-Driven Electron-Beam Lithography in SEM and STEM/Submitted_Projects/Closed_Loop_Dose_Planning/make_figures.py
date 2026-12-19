"""Figures for the TwinLitho 3.21 submission. All scoring uses the original numpy simulator."""
import csv, sys
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch
from twin_torch import *
from train import UNet, plan, CAP
from evaluate import refine, summarize, NOM_NP, EVAL

COL = {'Uniform': '#9aa0a6', 'Physics 35 (official)': '#c0504d', 'Physics-TA 35': '#e69f00',
       'Hybrid-nominal': '#2b6cb0', 'Hybrid-nominal + refine 5': '#1d4e89', 'Hybrid-robust': '#2f9e6e', 'Hybrid-robust + refine 5': '#1b6e4a'}


def bar_chart(rows, path, methods, labels=None):
    splits = list(EVAL)
    s = {(r['split'], r['method']): r for r in summarize(rows)}
    fig, ax = plt.subplots(figsize=(10, 3.8), constrained_layout=True)
    w = 0.8 / len(methods)
    for j, m in enumerate(methods):
        vals = [s[(sp, m)]['IoU'] for sp in splits]
        b = ax.bar(np.arange(len(splits)) + (j - (len(methods) - 1) / 2) * w, vals, w, label=(labels or {}).get(m, m),
                   color=COL.get(m, None))
        for x, v in zip(b, vals): ax.text(x.get_x() + x.get_width() / 2, v + 0.01, f'{v:.2f}', ha='center', fontsize=7)
    ax.set(xticks=range(len(splits)), xticklabels=splits, ylabel='mean IoU', ylim=(0, 1.22))
    ax.legend(fontsize=7, ncol=3, loc='upper right', frameon=False); ax.spines[['top', 'right']].set_visible(False)
    fig.savefig(path, dpi=160); plt.close(fig)


def error_map(dev, tgt):
    e = np.zeros(tgt.shape); tgt = tgt.astype(bool); e[tgt & ~dev] = -1; e[dev & ~tgt] = 1; return e


def example_panels(path, cases, planners, proc, title=None):
    """cases: [(family, seed)], planners: {name: fn(target_np)->dose_np}, proc evaluates. Rows = (case, planner)."""
    ev = TwinLitho(proc); n = len(cases) * len(planners)
    fig, ax = plt.subplots(n, 4, figsize=(8.4, 2.05 * n), squeeze=False, constrained_layout=True)
    r = 0
    for fam, seed in cases:
        tgt = geometry(fam, seed)
        for name, fn in planners.items():
            d = fn(tgt); dev = ev.forward(d) >= 1; m = metrics(dev, tgt, .5)
            for a, im, t, cm in zip(ax[r], [tgt, d, dev, error_map(dev, tgt)],
                                    [f'target ({fam} {seed})', f'dose: {name}', f"developed  IoU {m['IoU']:.2f}", 'blue missed / red unintended'],
                                    ['gray', 'viridis', 'gray', 'coolwarm']):
                a.imshow(im, origin='lower', cmap=cm, vmin=-1 if cm == 'coolwarm' else None, vmax=1 if cm == 'coolwarm' else None)
                a.set_title(t, fontsize=7); a.axis('off')
            r += 1
    if title: fig.suptitle(title, fontsize=9)
    fig.savefig(path, dpi=150); plt.close(fig)


def load(path):
    n = UNet(); n.load_state_dict(torch.load(path)); n.eval(); return n


def torch_planner(net, k=0):
    nom_t = TorchTwin(NOMINAL)
    def f(t_np):
        t = to_t(t_np); d = plan(net, t, nom_t).detach()
        if k: d = refine(d, t, nom_t, k)
        return d[0, 0].numpy().astype(float)
    return f


def read_rows(path):
    out = []
    for r in csv.DictReader(open(path)):
        r['seed'] = int(r['seed']); [r.__setitem__(k, float(r[k])) for k in ('ms', 'mean_dose', 'IoU', 'Dice', 'edge_nm')]; out.append(r)
    return out
