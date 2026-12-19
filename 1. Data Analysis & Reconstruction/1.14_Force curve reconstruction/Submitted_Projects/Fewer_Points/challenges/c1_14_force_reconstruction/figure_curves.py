"""Main figure: full curves and the curves rebuilt from fewer points, typical and worst of 4,000, and what happens with too few points. Run after points_needed.py."""
import os, json, numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); Z = np.load(H + '/results/curves.npz'); J = json.load(open(H + '/results/points_needed.json'))
plt.rcParams.update({'font.size': 12, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False})
fig, ax = plt.subplots(2, 3, figsize=(16, 8.6), layout='constrained')
for i, (m, t, good, bad) in enumerate((('slow lever, map 1', 'Slow lever, 4.9 kHz', 8, 16), ('WM0.8PTD, 10 kHz', 'WM0.8PTD, 10 kHz', 4, 8))):
    n = J[m]['points']; us = np.arange(612) / 612 * n / 3.0             # 3 million samples per second
    for j, (s, w, head) in enumerate(((good, 'typical', 'typical curve'), (good, 'worst', 'WORST of 4,000'), (bad, 'typical', 'TOO FEW, typical'))):
        f, r = Z['%s|%d|filter|%s' % (m, s, w)]; e = float(Z['%s|%d|filter|err' % (m, s)][int(w == 'worst')]); a = ax[i, j]; k = np.arange(0, n, s)
        a.plot(us, f, color='0.6', lw=4, label='full curve, %d points' % n); a.plot(us, r, color='#d62728', lw=1.4, label='rebuilt'); a.plot(k / 3.0, np.interp(k / n * 612, np.arange(612), r), 'o', ms=4, color='#1f3fbf', label='points kept, %d' % len(k))
        a.set_title('%s: %s\n1 point in %d, average error %.2f nm' % (t, head, s, e), fontsize=12, color='#a01515' if s == bad else 'k'); a.set_xlabel('time (µs)'); a.set_ylabel('bending caused by the surface (nm)'); a.legend(fontsize=9.5, loc='upper right')
        a.set_ylim(top=a.get_ylim()[1] + .25 * np.ptp(a.get_ylim()))
fig.savefig(H + '/curves.png', dpi=90)
