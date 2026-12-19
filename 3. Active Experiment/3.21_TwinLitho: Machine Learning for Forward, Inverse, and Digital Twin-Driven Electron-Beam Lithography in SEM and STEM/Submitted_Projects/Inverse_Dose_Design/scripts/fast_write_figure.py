"""Host vs our previous (nominal) plan vs the fast-write plan on the five new
shape families of new_shapes_eval.py (seed 19000, SEM PMMA/Si, 10 pA).

Each plan shows its delivered dose (one coloured pixel = one shot) and what it
prints, with IoU, shot count and the host's write-time estimate.
Writes figures/fast_write.png.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from tli import v2, path  # noqa: E402
from new_shapes_eval import new_shape, FAMILIES  # noqa: E402
from before_after import overlay, CMAP  # noqa: E402

tw = v2.tw
NAMES = {'spiral': 'Spiral', 'comb': 'Comb', 'star': 'Star', 'checker': 'Checkerboard', 'wire_dots': 'Wire + dots'}


def main(seed=19000):
    inst = tw.Instrument()
    fig, ax = plt.subplots(len(FAMILIES), 7, figsize=(10.4, 8.6))
    heads = ['Target', 'Host: dose', 'Host: printed', 'Previous: dose', 'Previous: printed',
             'Fast: dose', 'Fast: printed']
    for i, fam in enumerate(FAMILIES):
        s = tw.Settings.preset('SEM', 'PMMA/Si', seed=seed)
        t = new_shape(fam, seed)
        sim = v2.V2Sim(s)
        plans = [v2.deliver(tw.Model(s).inverse(t), s, inst), v2.solve(s, t, inst)[0],
                 path.fast_plan(s, t, inst)[0]]
        panels = [(t, 'gray_r', 0, 1, None)]
        for d in plans:
            us, shots = path.write_time(d, s, inst)
            iou = v2.iou(v2.develop(sim, d), t)
            dimg = np.ma.masked_where(d <= 0, d)
            panels += [(dimg, 'magma_r', 0, 4, f'{shots} shots\n{us:.0f} µs'),
                       (overlay(v2.develop(sim, d), t), CMAP, 0, 3, f'IoU {iou:.2f}')]
            print(f'{fam:10s} shots {shots:5d}  {us:6.1f} us  IoU {iou:.3f}')
        for j, (img, cm, lo, hi, lab) in enumerate(panels):
            a = ax[i, j]
            a.set_facecolor('white')
            im = a.imshow(img, cmap=cm, vmin=lo, vmax=hi, interpolation='nearest')
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_linewidth(0.4)
            if i == 0:
                a.set_title(heads[j], fontsize=8)
            if j == 0:
                a.set_ylabel(NAMES[fam], fontsize=8)
            if lab:
                a.text(0.03, 0.04, lab, transform=a.transAxes, fontsize=6.5, va='bottom',
                       bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=.85))
            if j == 1 and i == len(FAMILIES) - 1:
                dose_im = im
    fig.subplots_adjust(left=0.05, right=0.99, top=0.95, bottom=0.11, wspace=0.05, hspace=0.08)
    cax = fig.add_axes([0.2, 0.07, 0.25, 0.01])
    cb = fig.colorbar(dose_im, cax=cax, orientation='horizontal')
    cb.set_label('Delivered dose per shot (threshold = 1, cap = 4); white = no shot', fontsize=7)
    cb.ax.tick_params(labelsize=7)
    fig.legend(handles=[Patch(fc='#3a3a3a', label='printed, correct'), Patch(fc='#e69f00', label='missed'),
                        Patch(fc='#0072b2', label='extra')], loc='lower right', bbox_to_anchor=(0.98, 0.055),
               ncol=3, fontsize=7, frameon=False, handlelength=1, columnspacing=1)
    fig.text(0.05, 0.012, 'Shape families never used before; SEM PMMA/Si, 10 pA, host instrument defaults '
             '(0.01 µs tick, 0.1 µs settle per shot). Write time = host recipe estimate.', fontsize=7)
    out = ROOT / 'figures' / 'fast_write.png'
    fig.savefig(out, dpi=180)
    return out


if __name__ == '__main__':
    main()
