"""Full benchmark on the official TwinLitho splits (same cases, planner, evaluator and metrics as the notebook).

Methods
  Uniform, Physics 35          the notebook's baselines
  Ours-L                       developed-pattern logistic loss, L-BFGS-B, nominal process (solver.plan)
  Ours-L robust                same over a generic uncertainty ensemble (gain, core, +-1 px drift), never the test shift
  Ours-ML                      physics-trained U-Net (no dose maps as labels; trained through a differentiable twin)
  Ours-ML + refine             U-Net dose as the start of a short Ours-L refinement
  Ours closed-loop             one calibration exposure on the evaluator's process, fit gain/core/drift from the
                               developed mask only, then Ours-L on the fitted process (adds one exposure)
Writes results/benchmark_ours.csv (reference-CSV fields) and results/summary.json.
"""
import csv, json, sys, time
from dataclasses import replace
from multiprocessing import Pool
from pathlib import Path
import numpy as np

from solver import plan, PRESETS, TwinLitho, geometry, metrics
from calib import calibration_pattern, fit_process

PROCESS = replace(PRESETS['SEM', 'PMMA/Si'], dx=2, dy=-1)
SHIFTED = replace(PROCESS, dx=4, dy=0, gain=0.87, core=1.35)
TEST = [(f, s) for f in ('lines', 'dots', 'rings') for s in range(100, 104)]
UNSEEN = [('bowtie', s) for s in range(200, 208)]
SPLITS = {'Held-out layouts': (TEST, PROCESS), 'Unseen bowties': (UNSEEN, PROCESS), 'Process shift': (TEST, SHIFTED)}
_NETS = {}


def nets():
    if not _NETS:
        import torch
        from mlmodel import UNet
        torch.set_num_threads(1)
        for k in ('nominal', 'robust'):
            p = Path(f'unet_{k}.pt')
            if p.exists():
                n = UNet(); n.load_state_dict(torch.load(p, map_location='cpu')); n.eval(); _NETS[k] = n
    return _NETS


def methods(evaluator_process):
    from mlmodel import predict
    twin = TwinLitho(PROCESS)
    m = {
        'Uniform': lambda t: 1.6 * t,
        'Physics 35': lambda t: twin.inverse(t)[0],
        'Ours-L': lambda t: plan(t, PROCESS),
        'Ours-L robust': lambda t: plan(t, PROCESS, kind='robust', margin=0.05),
    }
    N = nets()
    if 'nominal' in N:
        m['Ours-ML'] = lambda t: predict(N['nominal'], t, PROCESS)
        m['Ours-ML + refine'] = lambda t: plan(t, PROCESS, initial=predict(N['nominal'], t, PROCESS), c_schedule=(32, 64), maxiter=25)
    if 'robust' in N:
        m['Ours-ML robust'] = lambda t: predict(N['robust'], t, PROCESS)

    def closed_loop(t):
        dc = calibration_pattern()
        observed = TwinLitho(evaluator_process).forward(dc) >= 1   # the one test exposure, developed
        return plan(t, fit_process(PROCESS, dc, observed))
    m['Ours closed-loop'] = closed_loop
    return m


def run_split(name):
    cases, ev_p = SPLITS[name]
    ev = TwinLitho(ev_p)
    rows = []
    for meth, fn in methods(ev_p).items():
        for fam, sd in cases:
            t = geometry(fam, sd, 80, PROCESS.pitch)
            t0 = time.perf_counter(); d = fn(t); ms = 1e3 * (time.perf_counter() - t0)
            d = np.clip(d, 0, PROCESS.cap)
            sc = metrics(ev.forward(d) >= 1, t, PROCESS.pitch)
            rows.append(dict(split=name, family=fam, seed=sd, method=meth, ms=ms, mean_dose=float(d.mean()), **sc))
        print(name, meth, 'IoU %.3f' % np.mean([r['IoU'] for r in rows if r['method'] == meth]), flush=True)
    return rows


if __name__ == '__main__':
    with Pool(3) as p:
        allrows = sum(p.map(run_split, list(SPLITS)), [])
    out = Path('results'); out.mkdir(exist_ok=True)
    with open(out / 'benchmark_ours.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, ['split', 'family', 'seed', 'method', 'ms', 'mean_dose', 'IoU', 'Dice', 'edge_nm']); w.writeheader(); w.writerows(allrows)
    summ = {}
    for name in SPLITS:
        summ[name] = {}
        for meth in dict.fromkeys(r['method'] for r in allrows):
            R = [r for r in allrows if r['split'] == name and r['method'] == meth]
            e = np.array([r['edge_nm'] for r in R], float); ok = np.isfinite(e)
            summ[name][meth] = dict(IoU=float(np.mean([r['IoU'] for r in R])), Dice=float(np.mean([r['Dice'] for r in R])),
                                    edge_nm=float(e[ok].mean()) if ok.any() else None, missing=f'{(~ok).sum()}/{len(e)}',
                                    mean_dose=float(np.mean([r['mean_dose'] for r in R])), ms=float(np.mean([r['ms'] for r in R])))
    json.dump(summ, open(out / 'summary.json', 'w'), indent=1)
    for name, d in summ.items():
        print('\n' + name)
        for meth, v in d.items():
            print(f"  {meth:18s} IoU {v['IoU']:.3f} Dice {v['Dice']:.3f} edge {v['edge_nm'] if v['edge_nm'] is None else round(v['edge_nm'], 2)} missing {v['missing']} dose {v['mean_dose']:.3f} {v['ms']:.0f} ms")
