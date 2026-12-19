"""Official-protocol scoring. Planning may use torch; every dose is scored with the ORIGINAL numpy simulator.

Splits (docs/REPRODUCIBILITY.md): held-out lines/dots/rings seeds 100-103, unseen bowties 200-207,
process shift = held-out targets, plan at nominal, evaluate under the shifted process.
Extra (ours): 'Hidden shift' = fresh shifted process that was never used in training.
"""
import csv, sys, time, argparse
import numpy as np, torch
from twin_torch import *
from train import UNet, plan, CAP

HELD = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(100, 104)]
BOW = [('bowtie', s) for s in range(200, 208)]
NOM_NP = TwinLitho(NOMINAL)
EVAL = {'Held-out layouts': (HELD, NOMINAL), 'Unseen bowties': (BOW, NOMINAL),
        'Process shift': (HELD, PUBLIC_SHIFT), 'Hidden shift': (HELD, HIDDEN_SHIFT)}
FIELDS = ['split', 'family', 'seed', 'method', 'ms', 'mean_dose', 'IoU', 'Dice', 'edge_nm']


def refine(dose0, target, twin, steps, lr=0.05):
    """Projected Adam steps on the dose, through the differentiable forward model."""
    dose = dose0.clone().requires_grad_()
    opt = torch.optim.Adam([dose], lr=lr)
    for _ in range(steps):
        loss = fidelity_loss(twin.forward(dose), target, dose, CAP).sum()
        opt.zero_grad(); loss.backward(); opt.step()
        with torch.no_grad():
            dose.clamp_(0, CAP)
    return dose.detach()


def make_methods(models, nom_t):
    m = {'Uniform': lambda t_np, t: torch.tensor(1.6 * t_np, dtype=torch.float32)[None, None],
         'Physics 35 (official)': lambda t_np, t: to_t(NOM_NP.inverse(t_np)[0]),
         'Physics-TA 35': lambda t_np, t: refine(1.6 * t, t, nom_t, 35),
         'Physics-TA 5': lambda t_np, t: refine(1.6 * t, t, nom_t, 5)}
    for name, net in models.items():
        m[name] = lambda t_np, t, net=net: plan(net, t, nom_t).detach()
        for k in (5, 10):
            m[f'{name} + refine {k}'] = (lambda t_np, t, net=net, k=k:
                                          refine(plan(net, t, nom_t).detach(), t, nom_t, k))
    return m


def run(models, splits=EVAL, methods=None):
    nom_t = TorchTwin(NOMINAL)
    meths = make_methods(models, nom_t)
    if methods: meths = {k: v for k, v in meths.items() if k in methods}
    rows = []
    for split, (cases, proc) in splits.items():
        ev = TwinLitho(proc)
        for fam, seed in cases:
            t_np = geometry(fam, seed); t = to_t(t_np)
            for name, fn in meths.items():
                t0 = time.perf_counter(); dose = fn(t_np, t); ms = 1e3 * (time.perf_counter() - t0)
                d = dose[0, 0].numpy().astype(float)
                assert np.isfinite(d).all() and d.min() >= 0 and d.max() <= CAP + 1e-6
                sc = metrics(ev.forward(d) >= 1, t_np, ev.process.pitch)
                rows.append(dict(split=split, family=fam, seed=seed, method=name, ms=ms,
                                 mean_dose=float(d.mean()), **sc))
    return rows


def summarize(rows):
    out = []
    for split in dict.fromkeys(r['split'] for r in rows):
        for name in dict.fromkeys(r['method'] for r in rows):
            d = [r for r in rows if r['split'] == split and r['method'] == name]
            e = np.array([r['edge_nm'] for r in d]); ok = e[np.isfinite(e)]
            out.append(dict(split=split, method=name, IoU=np.mean([r['IoU'] for r in d]),
                            Dice=np.mean([r['Dice'] for r in d]), edge=ok.mean() if len(ok) else np.nan,
                            missing=f'{len(e)-len(ok)}/{len(e)}', dose=np.mean([r['mean_dose'] for r in d]),
                            ms=np.mean([r['ms'] for r in d])))
    return out


def print_summary(rows):
    cur = None
    for s in summarize(rows):
        if s['split'] != cur: cur = s['split']; print(f'\n{cur}')
        print(f"  {s['method']:30} IoU {s['IoU']:.3f}  Dice {s['Dice']:.3f}  edge {s['edge']:.2f} nm  "
              f"missing {s['missing']:>5}  dose {s['dose']:.3f}  {s['ms']:.1f} ms")


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('--models', nargs='*', default=[])  # name=path
    ap.add_argument('--csv', default=None); ap.add_argument('--threads', type=int, default=2)
    a = ap.parse_args(); torch.set_num_threads(a.threads)
    models = {}
    for spec in a.models:
        name, path = spec.split('='); net = UNet(); net.load_state_dict(torch.load(path)); net.eval(); models[name] = net
    rows = run(models); print_summary(rows)
    if a.csv:
        with open(a.csv, 'w', newline='') as f:
            w = csv.DictWriter(f, FIELDS); w.writeheader(); w.writerows(rows)
