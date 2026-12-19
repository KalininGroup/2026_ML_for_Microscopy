"""The figure of the README. Usage: python figure.py real.npz real_final.npz leftover.npz results/test.json results/independent_test_A.json joint_contact.png
(real.npz from real_curves.py, real_final.npz from real_test.py; the bars at the bottom come from the saved results)"""
import json, os, sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.path.dirname(HERE), 'c1_15_contact_point')); import methods
real, F = (np.load(p, allow_pickle=True) for p in sys.argv[1:3]); use = ~np.isin(np.arange(2304), np.load(sys.argv[3])['pick']); T, I = (json.load(open(p)) for p in sys.argv[4:6]); OUT = sys.argv[6]; INK, SOFT, GRID = '#191919', '#5c5c5c', '#e6e6e6'
get = lambda i, k: F['%d|%s' % (i, k)]
COL = {'joint': '#1f6fe0', 'colleague': '#e8661a', 'fit': '#009e73', 'min': '#191919'}; NAME = {'joint': 'joint network', 'colleague': "colleague's network", 'fit': 'our older fit', 'min': 'lowest deflection'}; KEY = {'joint': 'joint A, touch', 'colleague': 'colleague', 'fit': 'our fit'}
plt.rcParams.update({'font.size': 12, 'axes.edgecolor': SOFT, 'axes.labelcolor': INK, 'xtick.color': SOFT, 'ytick.color': SOFT, 'axes.spines.top': False, 'axes.spines.right': False, 'text.color': INK}); f, ax = plt.subplots(2, 3, figsize=(16, 10))

# ------------------------------------------------ top: the most typical soft curve of each map (closest to the median of its group in all the answers), not chosen by eye
for i, (a, title) in enumerate(zip(ax[0], ('REAL: slow lever', 'REAL: WM0.8PTD, 10 kHz', 'REAL: 18 kHz, refused by both'))):
    x = real['%d_x0' % i].astype(np.float32); t = {k: get(i, v)[0] for k, v in KEY.items()}; t['min'] = methods.dip_min(x, nsig=4., look=70).astype(float); m = (real['%d_slope' % i] < (.65, .86, .75)[i]) & use; y = methods.flat(x[:, :420], w=3)[0]
    if i == 2: m &= (get(i, KEY['joint'])[2] > 0) & (get(i, KEY['colleague'])[2] > 0)
    V = np.stack([*t.values(), 10 * y[np.arange(2304), t['min'].astype(int)]], 1); med = np.median(V[m], 0); q = np.flatnonzero(m)[np.argmin((np.abs(V[m] - med) / (1 + np.median(np.abs(V[m] - med), 0))).sum(1))]; sh = 306 - int(real['%d_P' % i].argmin())
    lo, hi = 130, 304; y = y[q]; w = np.arange(lo, hi); low = y[lo:hi].min(); top = min(y[lo:hi].max(), -3.2 * low); r = top - low; a.axhline(0, color='#cccccc', lw=1, zorder=0); a.plot(w + sh, y[w], color='#7a7a7a', lw=2.4)
    for n, (k, v) in enumerate(sorted(((k, v[q]) for k, v in t.items()), key=lambda s: s[1])): h = top + r * (.62 - .13 * n); a.plot([v + sh] * 2, [low - .1 * r, h], color=COL[k], lw=2.4, ls='--' if k == 'min' else '-'); a.text(v + sh + 2, h, NAME[k], color=COL[k], va='center', weight='bold')
    a.set_xlim(lo + sh, hi + sh); a.set_ylim(low - .12 * r, top + .7 * r); a.set_title(title, loc='left', fontsize=13, weight='bold'); a.set_xlabel('time (samples; the lever turns back at 306)')
ax[0, 0].set_ylabel('deflection (nm)')

# ------------------------------------------------ bottom left: simulated curves, true contact known
a = ax[1, 0]; G = ['slow\nlever', '10 kHz', '18 kHz', "tester's\ncurves"]; rows = {'joint': 'joint A', 'colleague': 'colleague, given turn', 'fit': 'our fit'}
for n, (k, key) in enumerate(rows.items()):
    v = [T['unseen %s' % s]['ft']['methods'][key]['all'][0] for s in ('slow', 'WM08 10kHz', 'WM08 18kHz')] + [I['ft'][{'joint': 'joint A', 'colleague': 'colleague_turn', 'fit': 'our older fit'}[k]]['all']['all'][0]]
    p = np.arange(4) + (n - 1) * .27; a.bar(p, v, .25, color=COL[k], label=NAME[k]); [a.text(q, w + .03, '%.2f' % w, ha='center', fontsize=10) for q, w in zip(p, v)]
a.set_xticks(range(4), G); a.set_ylabel('distance from the true contact, median (nm)'); a.set_title('SIMULATED curves, truth known:\nthe joint network is first', loc='left', fontsize=13, weight='bold'); a.legend(frameon=False, loc='upper right'); a.grid(axis='y', color=GRID); a.set_axisbelow(True)

# ------------------------------------------------ bottom middle: real curves, how well the answer repeats at the same share refused
sys.argv = ['', sys.argv[1], sys.argv[2], sys.argv[3], os.devnull]; import contextlib, io
with contextlib.redirect_stdout(io.StringIO()): import repeatability as rep
a = ax[1, 1]; share = np.linspace(.3, 1, 15)
for i, ls in ((1, '--'), (2, '-')):
    soft = real['%d_slope' % i] < (.65, .86, .75)[i]
    for k in ('joint', 'colleague'): v = get(i, KEY[k]); d = rep.change(i, v[0], v[1], soft); y = [rep.scatter(d, rep.kept(v, soft, s)) for s in share]; a.plot(100 * share, y, color=COL[k], ls=ls, lw=2.4)
a.text(31, .70, '10 kHz (dashed): level', color=SOFT, va='bottom'); a.text(67, .335, "18 kHz, colleague's", color=COL['colleague'], weight='bold', va='center'); a.text(31, .535, '18 kHz, joint', color=COL['joint'], weight='bold', va='center')
a.set_ylim(.2, .95); a.set_xlabel('share of curves kept, the surest first (%)'); a.set_ylabel('scatter between two scans, median (nm)'); a.set_title("REAL curves, truth unknown: at 18 kHz\nthe colleague's network repeats better", loc='left', fontsize=13, weight='bold'); a.grid(axis='y', color=GRID)

# ------------------------------------------------ bottom right: refusals on real curves
a = ax[1, 2]
for n, k in enumerate(KEY): v = [100 * get(i, KEY[k])[2][use].mean() for i in range(3)]; p = np.arange(3) + (n - 1) * .27; a.bar(p, v, .25, color=COL[k], label=NAME[k]); [a.text(q, w + 1, '%.0f' % w, ha='center', fontsize=11) for q, w in zip(p, v)]
a.set_xticks(range(3), G[:3]); a.set_ylim(0, 100); a.set_ylabel('real curves refused by its own rule (%)'); a.set_title('REAL curves: at 18 kHz the joint\nnetwork refuses 60 %', loc='left', fontsize=13, weight='bold'); a.legend(frameon=False, loc='upper left'); a.grid(axis='y', color=GRID); a.set_axisbelow(True)
plt.tight_layout(h_pad=2.5); plt.savefig(OUT, dpi=90)
