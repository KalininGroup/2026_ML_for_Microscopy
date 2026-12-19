"""Figures and image errors from the saved results."""
import json, os
import numpy as np
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from twin import Twin, HERE, IX, SENSORS, programme
from scan import raster, image, correct, surface, SIZE
from predictor import line, PB, ROOM, OBS
plt.rcParams.update({'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'axes.titlesize': 10.5})
BL, OR, GR, GY, VE = '#0072B2', '#D55E00', '#009E73', '#8a8a8a', '#CC79A7'
res = lambda f: os.path.join(HERE, 'results', f)

# 1. real microscope ------------------------------------------------------------------------------------
m = np.load(res('measured.npz')); R = json.load(open(res('measured.json')))
f = plt.figure(figsize=(11, 7.2)); g = f.add_gridspec(3, 2, height_ratios=[1, 2, 1.7], hspace=.5, wspace=.25)
a = f.add_subplot(g[0, :]); a.plot(m['tr'], m['Tr'], 'k', lw=1.3); a.plot(m['te'], m['Te'], 'k', lw=1.3); a.set_ylabel('room (°C)'); a.set_xlim(0, 62); a.set_title('Real AFM with an aluminium bridge (digitised from US 9,116,168, fig. 7)', loc='left')
b = f.add_subplot(g[1, :], sharex=a); b.axvspan(2, 21.2, color='#f1f1f1', lw=0); b.fill_between(m['t'], -m['hi'][:, 1], -m['lo'][:, 1], color=BL, alpha=.18, lw=0, label='twin, not fitted: 300 possible instruments (5-95 %)')
b.plot(m['t'], -m['nom'][:, 1], color=BL, lw=1.2, label='twin, not fitted: nominal instrument'); b.plot(m['tr'], m['ytr'], 'k', lw=1); b.plot(m['t'], -m['y'], 'k', lw=1, label='measured')
Y = np.genfromtxt(os.path.join(HERE, 'measured', 'bruker_fig7_y.csv'), delimiter=',', skip_header=2); Y = Y[(Y[:, 0] == 1) & (Y[:, 1] > 21.2)]; b.plot(Y[:, 1], Y[:, 2], 'k', lw=1, ls=(0, (2, 1))); b.text(23.5, 3.2, 'not tested: no room record before', color='#555', fontsize=9)
b.plot(m['tr'], m['ytrp'], color=OR, lw=1.6); k = m['te'] >= m['t'][0]; b.plot(m['te'][k], m['pred_y'][k], color=OR, lw=1.6, label='one time constant, fitted only in the grey part')
b.set_ylabel('y drift rate (nm/min)'); b.set_xlabel('hours'); b.legend(loc='upper left', bbox_to_anchor=(.33, 1.12), fontsize=9); b.text(2.3, 17, 'fitted here', color='#555'); b.set_ylim(-8.5, 31)
for i, (key, tt) in enumerate((('same, starts 43.5-48 h (room transient)', 'Room dip, 43.5-48 h (27 scans, one event)'), ('same, other starts', 'Rest of the third day'))):
    c = f.add_subplot(g[2, i]); d = R['room log, y'][key]
    for j, (n, col) in enumerate((('no correction', GY), ('straight line', BL), ('temperature log', OR), ('temperature log + last rate', GR))): c.bar(np.arange(4) + (j - 1.5) * .2, [d[h][j] for h in ('10', '20', '30', '60')], .19, color=col, label=n)
    c.set_xticks(range(4), ['10', '20', '30', '60']); c.set_xlabel('time without position reading (min)'); c.set_ylabel('y error (nm rms)'); c.set_title(tt, loc='left')
    if i == 0: c.legend(fontsize=9)
f.savefig(os.path.join(HERE, 'measured.png'), dpi=130, bbox_inches='tight'); plt.close(f)

# 2. the twin on a programme, and what it does to scans -----------------------------------------------------
P = np.load(res('predictor.npz')); t, d, pr = P['t'], P['d'], P['p']; w = Twin(); T = w.run(t, programme(t, ROOM['B']), programme(t, PB)); tm = t / 60
f, ax = plt.subplots(2, 2, figsize=(11, 6.4), sharex=True); ax = ax.ravel()
for n, c in (('heater', OR), ('sample', VE), ('stand3', GR)): ax[0].plot(tm, T[:, IX[n]], color=c, label={'stand3': 'foot of the stand-off'}.get(n, n))
ax[0].legend(fontsize=9); ax[0].set_ylabel('°C'); ax[0].set_title('Hot parts (programme not used for the fit)', loc='left')
for n, c, l in (('chuck', GR, 'chuck'), ('head', BL, 'Z stage and head'), ('beam', 'k', 'bridge'), ('tip_holder', OR, 'tip holder'), ('base', GY, 'granite base')): ax[1].plot(tm, T[:, IX[n]] - T[0, IX[n]], color=c, label=l)
ax[1].plot(tm, programme(t, ROOM['B']) - 22.3, 'k:', lw=1, label='room'); ax[1].legend(fontsize=8, ncol=2); ax[1].set_ylabel('change (K)'); ax[1].set_title('The rest of the instrument', loc='left')
for i, c in enumerate((OR, VE, GR, BL)): ax[2].plot(tm, P['S'][:, i], color=c, lw=.8, label='sensor on ' + {'stand3': 'stand-off foot'}.get(SENSORS[i], SENSORS[i]))
ax[2].legend(fontsize=8); ax[2].set_ylabel('°C'); ax[2].set_title('Four simulated sensors (noise 0.03 K, lag 10 s)', loc='left'); ax[2].set_xlabel('minutes')
for k, c in enumerate((BL, GR, OR)): ax[3].plot(tm, d[:, k] - d[0, k], color=c, label='xyz'[k]); ax[3].plot(tm, pr[:, k], 'k--', lw=.8, label='predicted from temperatures' if k == 2 else None)
ax[3].set_ylabel('tip minus sample (nm)'); ax[3].legend(fontsize=9); ax[3].set_title('Drift (nominal instrument)', loc='left'); ax[3].set_xlabel('minutes'); f.tight_layout(); f.savefig(os.path.join(HERE, 'twin.png'), dpi=130); plt.close(f)

# 3. images: what drift does to one scan --------------------------------------------------------------------------------------------------
X, Y, ti = raster(); ref = surface(X, Y); rng = np.random.default_rng(3); out = {}; t0 = 113 * 60.; i0 = int(t0 / 10); obs = d + rng.normal(0, OBS, d.shape)
Z, D = image(ti, t, d, t0); w0 = 12; s0, _ = line(obs[i0 - w0 + 1:i0 + 1]); PL = [s0[k] * ti / 10 for k in range(3)]; PT = [np.interp(ti + t0, t, pr[:, k]) - np.interp(t0, t, pr[:, k]) for k in range(3)]
def heated(rate, wait):
    tt = np.arange(0, 5 * 3600, 10.); up = 35 / rate; dd = w.drift(w.run(tt, 22., programme(tt, [(0, 25), (30, 25), (30 + up, 60), (9999, 60)]))); return image(ti, tt, dd, (30 + up + wait) * 60)
top = [(f'{r} K/min to 60 °C, then {q} min', *heated(r, q)) for r, q in ((20, 0), (2, 0), (20, 10), (20, 60))]
low = [('not corrected', Z, D), ('straight line from the last 2 min', correct(Z, PL), [D[k] - PL[k] for k in range(3)]), ('temperature log', correct(Z, PT), [D[k] - PT[k] for k in range(3)])]
TK = [0, 300, 600, 900]


def pads(I, E):
    """Height read on the top of each pad: {(column, row): (x, y, median)}. The pads are found with the known displacement E."""
    r = {}
    for i in range(3):
        for j in range(3):
            q = (np.abs(X + E[0] - 150 - 300 * i) < 50) & (np.abs(Y + E[1] - 150 - 300 * j) < 50) & np.isfinite(I)
            if q.sum() > 300: r[i, j] = (X[q].mean(), Y[q].mean(), float(np.median(I[q])))
    return r


def level(I): return I - np.nanpercentile(I, 20, axis=1, keepdims=True)


def column(f, ax, I, E, title, word):
    """Upper panel: height as recorded, with its own colour scale and the reading on each pad. Lower panel: the same, each line levelled."""
    lo, hi = np.nanmin(I), np.nanmax(I); h = ax[0].imshow(I, origin='lower', extent=(0, SIZE, 0, SIZE), cmap='cividis'); f.colorbar(h, ax=ax[0], fraction=.046, pad=.03)
    for x, y, v in pads(I, E).values(): ax[0].text(x, y, f'{v:.0f}', ha='center', va='center', fontsize=8.5, color='w' if (v - lo) / (hi - lo) < .6 else 'k')
    g = ax[1].imshow(level(I), origin='lower', extent=(0, SIZE, 0, SIZE), vmin=0, vmax=42, cmap='cividis'); f.colorbar(g, ax=ax[1], fraction=.046, pad=.03)
    ax[0].set_title(f'{title}\n{word}' + ('' if not word else f' (nm):\nx {E[0][-1, -1]:.0f}, y {E[1][-1, -1]:.0f}, z {E[2][-1, -1]:.0f}'), fontsize=10)
    for a in ax: a.set_xticks(TK); a.set_yticks(TK)
    ax[1].set_xlabel('fast axis (nm)')


O = [np.zeros_like(X)] * 3; key = 'height read on the pads, nm, rows from first to last scanned (true: 20 20 20 / 20 40 20 / 20 20 20)'; out[key] = {}
rows = lambda I, E: [[round(p[i, j][2], 1) if (i, j) in p else None for i in range(3)] for p in (pads(I, E),) for j in range(3)]
f, ax = plt.subplots(2, 5, figsize=(17, 7.0))
column(f, ax[:, 0], ref, O, 'True surface\n', '')
for k, (n, I, E) in enumerate(top):
    column(f, ax[:, k + 1], I, E, n, 'drift at the end'); out[n] = [round(float(e[-1, -1]), 1) for e in E]
    out[key][n] = {'as recorded': rows(I, E), 'each line levelled': rows(level(I), E)}
ax[0, 0].set_ylabel('HEIGHT AS RECORDED (nm)\nown colour scale in each panel\n\nslow axis (nm), 17 min upwards'); ax[1, 0].set_ylabel('SAME SCANS, EACH LINE LEVELLED\none colour scale (nm)\n\nslow axis (nm), 17 min upwards')
f.tight_layout(); f.savefig(os.path.join(HERE, 'scans.png'), dpi=100, bbox_inches='tight'); plt.close(f)

# 4. extra: correction of one scan ------------------------------------------------------------------------------
f, ax = plt.subplots(2, 5, figsize=(17, 7.0)); column(f, ax[:, 0], ref, O, 'True surface\n', '')
for k, (n, I, E) in enumerate(low):
    column(f, ax[:, k + 1], I, E, n, 'left at the end' if k else 'drift at the end'); m = '75 C, 5 min after the ramp: ' + n
    out[m] = {'end': [round(float(e[-1, -1]), 1) for e in E], 'rms': [round(float(np.sqrt(np.mean(np.square(e)))), 1) for e in E]}; out[key][m] = {'as recorded': rows(I, E)}
    ax[0, 4].plot(ti[:, 0] / 60, -E[2][:, 0], color=(GY, BL, OR)[k], label=n.split(' from')[0])
ax[0, 0].set_ylabel('HEIGHT AFTER THE CORRECTION (nm)\nown colour scale in each panel\n\nslow axis (nm), 17 min upwards'); ax[1, 0].set_ylabel('SAME, EACH LINE LEVELLED\none colour scale (nm)\n\nslow axis (nm), 17 min upwards')
a = ax[0, 4]; a.axhline(0, color='k', lw=.6); a.set_ylim(-1000, 1000); a.legend(fontsize=8.5, loc='lower left'); a.set_xlabel('time in the scan (min)'); a.set_title('error of the height (nm)', fontsize=10); ax[1, 4].axis('off')
f.tight_layout(); f.savefig(os.path.join(HERE, 'correction.png'), dpi=100, bbox_inches='tight'); plt.close(f)
json.dump(out, open(res('images.json'), 'w'), indent=1); print(json.dumps(out, indent=1))
