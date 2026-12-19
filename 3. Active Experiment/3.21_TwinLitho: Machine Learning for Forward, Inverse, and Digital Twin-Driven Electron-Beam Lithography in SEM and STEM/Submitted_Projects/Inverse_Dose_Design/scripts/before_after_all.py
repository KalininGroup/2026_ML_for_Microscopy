"""Before / after on all 13 shape families: target, the host's v2 inverse (dose and print)
and our margin planner (dose and print), one unseen layout per family.

Same setup as scripts/before_after.py (SEM PMMA/Si, 10 pA, delivered dwell-tick doses,
prints from the host's own v2 forward model), plus the five families of
scripts/new_shapes_eval.py (seed 19000). Columns are shapes, so the figure is wide.
Writes figures/before_after_all.png.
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
from tli import v2  # noqa: E402
from external_eval import novel_shape  # noqa: E402
from new_shapes_eval import new_shape  # noqa: E402
from before_after import CMAP, overlay  # noqa: E402

tw = v2.tw
SHAPES = [('lines', 7000), ('dots', 7000), ('rings', 7000), ('bowtie', 2026),
          ('cross', 7000), ('lbend', 7000), ('letters', 7000), ('polygon', 7000),
          ('spiral', 19000), ('comb', 19000), ('star', 19000), ('checker', 19000), ('wire_dots', 19000)]
NAMES = {'lines': 'Lines', 'dots': 'Dots', 'rings': 'Rings', 'bowtie': 'Bowtie\n(portal case)',
         'cross': 'Cross*', 'lbend': 'L-bend\n+ stub*', 'letters': 'Letters*', 'polygon': 'Polygons*',
         'spiral': 'Spiral*', 'comb': 'Comb*', 'star': 'Star*', 'checker': 'Checker-\nboard*',
         'wire_dots': 'Wires\n+ dots*'}
HOSTFAM = ('lines', 'dots', 'rings', 'bowtie')


def target(fam, sd):
    if fam in HOSTFAM:
        return tw.layout(fam, sd)
    return new_shape(fam, sd) if sd >= 19000 else novel_shape(fam, sd)


def main():
    inst = tw.Instrument()
    rows = ['Target', 'Host:\ndose', 'Host:\nprinted', 'Ours:\ndose', 'Ours:\nprinted']
    fig, ax = plt.subplots(5, len(SHAPES), figsize=(19, 8.4))
    ious = []
    for j, (fam, sd) in enumerate(SHAPES):
        s = tw.Settings.preset('SEM', 'PMMA/Si', seed=sd)
        t = target(fam, sd)
        sim = v2.V2Sim(s)
        host = v2.deliver(tw.Model(s).inverse(t), s, inst)
        ours, _ = v2.solve(s, t, inst)
        panels = [(t, 'gray_r', 0, 1)]
        iu = []
        for d in (host, ours):
            p = v2.develop(sim, d)
            panels += [(d, 'magma', 0, 4), (overlay(p, t), CMAP, 0, 3)]
            iu.append(v2.iou(p, t))
        ious.append((fam, *iu))
        for i, (img, cm, lo, hi) in enumerate(panels):
            a = ax[i, j]
            im = a.imshow(img, cmap=cm, vmin=lo, vmax=hi, interpolation='nearest')
            a.set_xticks([]); a.set_yticks([])
            for sp in a.spines.values():
                sp.set_linewidth(0.4)
            if i == 1:
                dose_im = im
            if i == 0:
                a.set_title(NAMES[fam], fontsize=12, loc='center', va='bottom')
            if j == 0:
                a.set_ylabel(rows[i], fontsize=13, rotation=0, ha='right', va='center', labelpad=8)
            if i in (2, 4):
                v = iu[i // 2 - 1]
                a.set_xlabel(f'{v:.2f}', fontsize=13, labelpad=2,
                             color='#1f5fbf' if i == 4 else '#555555', fontweight='bold' if i == 4 else 'normal')
        print(f'{fam:10s} host {iu[0]:.3f}  ours {iu[1]:.3f}')
    fig.subplots_adjust(left=0.065, right=0.995, top=0.9, bottom=0.17, wspace=0.06, hspace=0.32)
    h = np.mean([x[1] for x in ious]); o = np.mean([x[2] for x in ious])
    fig.suptitle(f'Host baseline vs ours on all 13 shape families (IoU under each print; mean {h:.2f} → {o:.2f})',
                 fontsize=15, x=0.065, ha='left', y=0.995)
    cax = fig.add_axes([0.065, 0.085, 0.22, 0.014])
    cb = fig.colorbar(dose_im, cax=cax, orientation='horizontal')
    cb.set_label('Dose (threshold = 1, cap = 4)', fontsize=11)
    cb.ax.tick_params(labelsize=10)
    fig.legend(handles=[Patch(fc='#3a3a3a', label='printed, correct'), Patch(fc='#e69f00', label='missed'),
                        Patch(fc='#0072b2', label='extra')], loc='lower center', bbox_to_anchor=(0.5, 0.06),
               ncol=3, fontsize=12, frameon=False)
    fig.text(0.995, 0.06, '* shape type the host never generates\nSEM PMMA/Si, 10 pA, doses after dwell-tick rounding, unseen seeds',
             fontsize=10, ha='right', va='bottom', color='#555')
    fig.savefig(ROOT / 'figures' / 'before_after_all.png', dpi=200)


if __name__ == '__main__':
    main()
