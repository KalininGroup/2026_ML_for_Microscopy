"""From a Nanosurf WaveMode file (.nhf) to first touch by the joint network. Used by predict.py and by the one-command report (../c1_13_15_wavemode_report/report.py).
Curves come in as in real_curves.py: deflection minus free wave, and the free position of the tip = height factor x free wave, shifted by the stored delay."""
import json, os, sys, numpy as np, torch, network
HERE = os.path.dirname(os.path.abspath(__file__)); RE = os.path.join(os.path.dirname(HERE), 'c1_13_15_wavemode_report')
if RE not in sys.path: sys.path.append(RE)
from reader import AnyMap, NotWaveMode, NPTS
import calib, feat, methods
TRAINED = dict(period=(14, 60), points=(128, 612), stroke=(25, 460))     # what the network has seen: ringing period (samples of 612), points per curve, stroke (nm)
ORANGE = '#f47230'


def curves(m, cal, grid=48):
    """m: AnyMap, cal: dict(a, phi) -> dict with x (n, 612) nm, P (612,) nm, period (samples of 612), raw (points per curve in the file), k, iy, ix (rows and columns of the pixels; grid 0 = every pixel), notes"""
    iy, ix = (np.arange(n) if not grid or grid >= n else np.unique(np.linspace(0, n - 1, grid).astype(int)) for n in (m.npix, m.nx)); notes = []
    x = np.concatenate([feat.to_x(m.rows(r, r + 1)[0][ix], m)[1] for r in iy]).astype(np.float32); P = calib.position(m.fw * m.nm_per_count, cal); f0 = float(m.attrs.get('spm_probe_calibration_resonance_frequency', 'nan'))
    if np.isfinite(f0) and f0 > 0 and np.isfinite(m.freq): period = NPTS * m.freq / f0
    else: period = methods.ringing(x[:2000], P[None])[0]; notes.append('the file does not hold the resonance of the lever; its ringing period (%.1f of 612 samples) was measured on the curves' % period)
    for what, v in (('period', period), ('points', m.nraw), ('stroke', float(np.ptp(P)))):
        if not TRAINED[what][0] <= v <= TRAINED[what][1]: notes.append('%s %.4g is outside the training of the network (%g to %g)' % (dict(period='ringing period', points='points per curve', stroke='stroke (nm)')[what], v, *TRAINED[what]))
    return dict(x=x, P=P, fw=(m.fw * m.nm_per_count).astype(np.float32), period=period, raw=m.nraw, k=m.k, iy=iy, ix=ix, notes=notes)


def load(weights=''):
    """networks (on the graphics card if there is one) and the limit above which a curve is refused"""
    w = weights or HERE + '/weights/A.pt'; return network.load(w, 'cuda' if torch.cuda.is_available() else 'cpu'), json.load(open(os.path.join(os.path.dirname(w), 'limits.json')))[os.path.basename(w)]['limit']


def touch(C, nets, limit, batch=512):
    """first touch and the minimum of the dip for every curve (samples of 612), expected errors (samples), refused, and
    depth = how far the tip still goes down after first touch (nm) = height of the tip at first touch - its lowest height"""
    x, P = C['x'], C['P']; dv = next(nets[0].parameters()).device; sh = 306 - int(P.argmin()); out = []
    if abs(sh) > 36: raise ValueError('the free wave turns at sample %d of 612, not near the middle: the network cannot be used' % P.argmin())
    for i in range(0, len(x), batch):
        X = torch.tensor(np.roll(x[i:i + batch], sh, 1).copy()).to(dv); n = len(X); t, s, no = network.predict(nets, network.prepare(X, torch.tensor(np.roll(P, sh).copy())[None].to(dv), torch.full((n,), float(C['period'])), torch.full((n,), float(C['raw'])))); out.append(torch.cat([t - sh, s + 100 * (no >= .5)], 1).cpu().numpy())
    t, m, st, sm = np.concatenate(out).T; z = P[None] + x - np.median(x[:, 40:130], 1, keepdims=True); u = np.clip(t, 0, 610.9); j = u.astype(int); a = np.arange(len(t)); zt = z[a, j] * (1 - u + j) + z[a, j + 1] * (u - j)
    return dict(first_touch=t, minimum=m, touch_sigma=st, minimum_sigma=sm, refused=st > limit, depth_nm=zt - z[:, 150:460].min(1), touch_height_nm=zt)


def typical(T, mask):
    """the curve shown for a group: first touch nearest to the median of the group (the same for every file; nothing is picked by hand)"""
    j = np.flatnonzero(mask); return None if not len(j) else int(j[np.argmin(np.abs(T['first_touch'][j] - np.median(T['first_touch'][j])))])


def draw_map(ax, C, T, size_um, height_um):
    import matplotlib; shape = (len(C['iy']), len(C['ix'])); v = np.where(T['refused'], np.nan, T['depth_nm']).reshape(shape); cm = matplotlib.colormaps['Blues'].copy(); cm.set_bad(ORANGE); ok = np.isfinite(v)
    lo, hi = np.percentile(v[ok], [2, 98]) if ok.any() else (0, 1); h = ax.imshow(v, extent=(0, size_um, 0, height_um), origin='lower', interpolation='nearest', cmap=cm, vmin=lo, vmax=hi)
    ax.figure.colorbar(h, ax=ax, fraction=.046).set_label('nm'); ax.set_title('Depth after first touch\norange: refused, %.0f %%' % (100 * T['refused'].mean())); ax.set_xlabel('x (um)'); ax.set_ylabel('y (um)')


def draw_curves(ax, C, T, groups):
    """groups: [(name, colour, mask)]: the typical kept curve of each, and the typical refused one, one above the other; line = first touch, cross = lowest point of the dip"""
    pick = [(n, c, typical(T, g & ~T['refused'])) for n, c, g in groups]; big = [(n, c, g) for n, c, g in groups if (g & T['refused']).any()]
    if big: n, c, g = max(big, key=lambda q: (q[2] & T['refused']).sum()); pick.append(('refused (%s)' % n, ORANGE, typical(T, g & T['refused'])))
    pick = [q for q in pick if q[2] is not None]; a, b = 120, 290; Y = []
    for n, c, i in pick: y = C['x'][i] - np.median(C['x'][i][40:130]); Y.append(y)
    if not Y: return
    low = min(y[a:b].min() for y in Y); cut = 3.0 * max(-low, 1e-3); gap = 4.6 * max(-low, 1e-3)
    for q, ((n, c, i), y) in enumerate(zip(pick, Y)):
        o = -q * gap; t, m = T['first_touch'][i], T['minimum'][i]; s = np.arange(a, b); v = y[a:b].copy(); up = np.flatnonzero(v > cut); e = up[0] if len(up) else len(v); ax.plot(s[:e], v[:e] + o, color=c, lw=1.4); ax.text(a + 2, o + .35 * cut, n, color=c, fontsize=10); ax.axhline(o, color='.8', lw=.6, zorder=0)
        ax.plot([t, t], [o + 1.25 * low, o + .5 * cut], color='k', lw=1.6, ls='--' if 'refused' in n else '-'); ax.plot(m, np.interp(m, np.arange(612), y) + o, 'kx', ms=6)
    ax.set_xlim(a, b); ax.set_xlabel('sample of 612 (turning point: %d)' % C['P'].argmin()); ax.set_ylabel('deflection (nm), each curve shifted'); ax.set_title('Typical curves. Line: first touch,\ncross: lowest point of the dip')
