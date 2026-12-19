"""One-page comparison of the host's planner and ours on every shape family and every
test in this repository, read from the result CSVs in results/. Writes figures/compare_all.png.

Shape families (a): portal score (IoU after dwell-tick rounding) on unseen layouts, from
results/external_sweep.csv (4 instrument presets x 3 seeds per family) and
results/new_shapes_eval.csv (5 new families, generated after the planners were fixed).
Tests (b): results/benchmark.csv, stress_test.csv, robust_test.csv, closedloop_test.csv;
the portal default case is scored from submissions/ with the portal's scoring rule.
"""
import sys, csv, json
from collections import defaultdict
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
R = ROOT / 'results'
HOST, OURS, BEST = '#8c8c8c', '#1f5fbf', '#d55e00'
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 14, 'axes.labelsize': 12,
                     'xtick.labelsize': 11, 'ytick.labelsize': 12, 'legend.fontsize': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'legend.frameon': False,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})


def rows(name):
    return list(csv.DictReader(open(R / name)))


def mean(rs, col, **match):
    v = [float(r[col]) for r in rs if all(r[k] == x for k, x in match.items())]
    assert v, (col, match)
    return float(np.mean(v)), len(v)


# ---------------------------------------------------------------- (a) shape families
fam = []
sw, ns = rows('external_sweep.csv'), rows('new_shapes_eval.csv')
NAMES = {'lbend': 'L-bend + stub', 'polygon': 'polygons', 'checker': 'checkerboard',
         'wire_dots': 'wires + dots'}
for f in dict.fromkeys(r['family'] for r in sw):
    h, n = mean(sw, 'virtual_iou', family=f, method='Host v2 inverse')
    o, _ = mean(sw, 'virtual_iou', family=f, method='Margin (ours)')
    fam.append((NAMES.get(f, f), h, o, n, f not in ('lines', 'dots', 'rings', 'bowtie')))
for f in dict.fromkeys(r['family'] for r in ns):
    h, n = mean(ns, 'virtual_iou', family=f, method='Host v2 inverse')
    o, _ = mean(ns, 'virtual_iou', family=f, method='Ours, nominal')
    fam.append((NAMES.get(f, f), h, o, n, True))
fam.sort(key=lambda t: t[1])

# ---------------------------------------------------------------- (b) tests
bm, st, rt, cl = rows('benchmark.csv'), rows('stress_test.csv'), rows('robust_test.csv'), rows('closedloop_test.csv')
from tli.v2 import evaluate_pair
def portal(prefix):
    d = ROOT / 'submissions'
    base = 'bowtie2026_SEM_PMMA-Si_10pA'
    f = lambda k: json.load(open(d / f'{prefix}{base}_{k}.json'))
    return evaluate_pair(f('inverse'), f('digital_twin'))['mean_iou']

tests = []   # label, host, ours, (best, best label) or None
for split, lab in [('Held-out layouts', 'Benchmark: held-out layouts'),
                   ('Unseen bowties', 'Benchmark: never-seen bowties')]:
    tests.append((lab, mean(bm, 'IoU', split=split, method='Physics 35')[0],
                  mean(bm, 'IoU', split=split, method='Margin L-BFGS')[0], None))
tests.append(('Benchmark: shifted process', mean(bm, 'IoU', split='Process shift', method='Physics 35')[0],
              mean(bm, 'IoU', split='Process shift', method='Margin L-BFGS')[0],
              (mean(bm, 'IoU', split='Process shift', method='Margin calibrated (1 test print)')[0], 'one calibration print')))
tests.append(('Portal default case (bowtie, 10 pA)', None, portal(''), (portal('robust_'), 'robust planner')))
for sc, lab in [('nominal', 'Independent simulator: no error'), ('gain -8%', 'Independent simulator: dose 8 % low'),
                ('blur +25%', 'Independent simulator: beam 25 % blurrier'),
                ('combined', 'Independent simulator: all errors')]:
    tests.append((lab, mean(st, 'iou', scenario=sc, method='Host v2 inverse')[0],
                  mean(st, 'iou', scenario=sc, method='Ours')[0], None))
ROB = [m for m in dict.fromkeys(r['method'] for r in rt) if 'frozen' in m][0]
for col, lab in [('lab_mean', 'Sealed test: random lab errors'), ('lab_worst', 'Sealed test: worst of 6 lab errors')]:
    tests.append((lab, mean(rt, col, method='Host v2 inverse')[0], mean(rt, col, method='nominal (ours)')[0],
                  (mean(rt, col, method=ROB)[0], 'robust planner')))
CAL = [m for m in dict.fromkeys(r['method'] for r in cl) if 'frozen' in m][0]
tests.append(('Sealed test: unknown machine + drift', mean(cl, 'mean', method='Host v2 inverse')[0],
              mean(cl, 'mean', method='ours, nominal (open loop)')[0],
              (mean(cl, 'mean', method=CAL)[0], 'calibrate, then robust')))

# the host's own v2 inverse on the same case, scored as in scripts/external_eval.py case
from tli import v2
import tli.v2 as _v2
tw = _v2.tw
_s = tw.Settings.preset('SEM', 'PMMA/Si', family='bowtie', seed=2026)
_t = tw.layout('bowtie', 2026)
_h = tw.Model(_s).inverse(_t)
HOST_CASE = (v2.iou(v2.develop(v2.V2Sim(_s), _h), _t)
             + v2.iou(v2.develop(v2.V2Sim(_s), v2.deliver(_h, _s, tw.Instrument())), _t)) / 2
tests = [(l, HOST_CASE if h is None else h, o, b) for l, h, o, b in tests]

# ---------------------------------------------------------------- draw
fig = plt.figure(figsize=(17, 8.6))
a = fig.add_axes([0.11, 0.1, 0.24, 0.78])
b = fig.add_axes([0.62, 0.1, 0.26, 0.78])

def dumbbell(ax, items, labels):
    y = np.arange(len(items))
    for i, it in enumerate(items):
        h, o = it[1], it[2]
        ax.plot([h, o], [i, i], color='#cccccc', lw=3, zorder=1)
        ax.plot(h, i, 'o', color=HOST, ms=10, zorder=2)
        ax.plot(o, i, 'o', color=OURS, ms=10, zorder=3)
        ax.text(1.03, i, f'{h:.2f} → {o:.2f}', va='center', fontsize=11, transform=ax.get_yaxis_transform())
    ax.set_yticks(y, labels)
    ax.set_xlim(0, 1.0); ax.set_xticks([0, .25, .5, .75, 1])
    ax.grid(axis='x', color='#eeeeee'); ax.set_axisbelow(True)
    ax.tick_params(axis='y', length=0)

dumbbell(a, fam, [f'{n}{"*" if novel else ""}  (n={k})' for n, h, o, k, novel in fam])
a.set_xlabel('Portal IoU, unseen layouts')
a.set_title('a  Every shape family', pad=12)
fig.text(0.11, 0.005, '* shape family the host never generates. n = 4 instrument presets x 3 unseen seeds.', fontsize=11, color='#555')

dumbbell(b, tests[::-1], [t[0] for t in tests[::-1]])
for i, t in enumerate(tests[::-1]):
    if t[3]:
        v, lab = t[3]
        b.plot(v, i, 'D', color=BEST, ms=9, zorder=4)
        b.text(1.03, i - .38, f'{lab}: {v:.2f}', va='center', fontsize=10, color=BEST, transform=b.get_yaxis_transform())
b.set_xlabel('Mean IoU')
b.set_title('b  Every test', pad=12)
fig.legend(handles=[Line2D([], [], marker='o', ls='', color=HOST, ms=10, label='host baseline'),
                    Line2D([], [], marker='o', ls='', color=OURS, ms=10, label='ours (margin solver)'),
                    Line2D([], [], marker='D', ls='', color=BEST, ms=9, label='ours + robust planning or calibration')],
           loc='upper center', ncol=3, bbox_to_anchor=(.5, 1.03), fontsize=12)
fig.savefig(ROOT / 'figures/compare_all.png')
for t in fam: print(f'{t[0]:15} host {t[1]:.3f} ours {t[2]:.3f} n={t[3]}')
for t in tests: print(f'{t[0]:42} host {t[1]:.3f} ours {t[2]:.3f}', t[3] or '')
