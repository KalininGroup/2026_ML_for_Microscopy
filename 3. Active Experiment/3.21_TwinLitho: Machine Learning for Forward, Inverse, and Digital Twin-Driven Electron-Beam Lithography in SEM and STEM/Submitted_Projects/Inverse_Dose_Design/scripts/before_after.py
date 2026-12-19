"""Before / after figure: the host's v2 inverse vs our margin planner, one unseen layout per geometry.

Each row is one geometry on the portal's SEM PMMA/Si process at 10 pA. Doses
are the delivered dwell-tick doses; prints are the host's own v2 forward model.
Writes figures/before_after.png.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'scripts'))
from tli import v2  # noqa: E402
from external_eval import novel_shape  # noqa: E402

tw = v2.tw
ROWS = [('lines', 7000), ('dots', 7000), ('rings', 7000), ('bowtie', 2026),
        ('cross', 7000), ('lbend', 7000), ('letters', 7000), ('polygon', 7000)]
NAMES = {'lines': 'Lines', 'dots': 'Dots', 'rings': 'Rings', 'bowtie': 'Bowtie (portal case)',
         'cross': 'Cross*', 'lbend': 'L-bend + stub*', 'letters': 'Letters*', 'polygon': 'Polygons*'}
# 0 background, 1 printed correctly, 2 missed (should print, didn't), 3 extra (printed, shouldn't)
CMAP = ListedColormap(['#ffffff', '#3a3a3a', '#e69f00', '#0072b2'])


def overlay(mask, t):
    m, t = mask.astype(bool), t.astype(bool)
    return np.select([m & t, t & ~m, m & ~t], [1, 2, 3], 0)


def main():
    inst = tw.Instrument()
    fig, ax = plt.subplots(len(ROWS), 5, figsize=(7.2, 12.4))
    heads = ['Target (input)', 'Host: dose', 'Host: printed', 'Ours: dose', 'Ours: printed']
    for i, (fam, sd) in enumerate(ROWS):
        s = tw.Settings.preset('SEM', 'PMMA/Si', seed=sd)
        t = tw.layout(fam, sd) if fam in ('lines', 'dots', 'rings', 'bowtie') else novel_shape(fam, sd)
        sim = v2.V2Sim(s)
        host = v2.deliver(tw.Model(s).inverse(t), s, inst)
        ours, _ = v2.solve(s, t, inst)
        panels = [(t, 'gray_r', 0, 1)]
        for d in (host, ours):
            p = v2.develop(sim, d)
            panels += [(d, 'magma', 0, 4), (overlay(p, t), CMAP, 0, 3)]
        ious = [v2.iou(v2.develop(sim, host), t), v2.iou(v2.develop(sim, ours), t)]
        for j, (img, cm, lo, hi) in enumerate(panels):
            a = ax[i, j]
            im = a.imshow(img, cmap=cm, vmin=lo, vmax=hi, interpolation='nearest')
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_linewidth(0.4)
            if i == 0:
                a.set_title(heads[j], fontsize=8, loc='center')
            if j == 0:
                a.set_ylabel(NAMES[fam], fontsize=8)
            if j in (2, 4):
                a.text(0.03, 0.04, f'IoU {ious[j // 2 - 1]:.2f}', transform=a.transAxes, fontsize=7,
                       color='black', bbox=dict(boxstyle='round,pad=0.15', fc='white', ec='none', alpha=.85))
            if j == 1 and i == len(ROWS) - 1:
                dose_im = im
        print(f'{fam:8s} host {ious[0]:.3f}  ours {ious[1]:.3f}')
    fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.1, wspace=0.05, hspace=0.08)
    cax = fig.add_axes([0.25, 0.066, 0.3, 0.008])
    cb = fig.colorbar(dose_im, cax=cax, orientation='horizontal')
    cb.set_label('Dose (threshold = 1, cap = 4)', fontsize=7)
    cb.ax.tick_params(labelsize=7)
    from matplotlib.patches import Patch
    fig.legend(handles=[Patch(fc='#3a3a3a', label='printed, correct'), Patch(fc='#e69f00', label='missed'),
                        Patch(fc='#0072b2', label='extra')], loc='lower right', bbox_to_anchor=(0.98, 0.045),
               ncol=3, fontsize=7, frameon=False, handlelength=1, columnspacing=1)
    fig.text(0.08, 0.006, '* shape type the host never generates. SEM PMMA/Si, 10 pA, doses after dwell-tick quantization; '
             'unseen seeds.', fontsize=7)
    out = ROOT / 'figures' / 'before_after.png'
    fig.savefig(out, dpi=200)
    return fig, out


if __name__ == '__main__':
    main()
