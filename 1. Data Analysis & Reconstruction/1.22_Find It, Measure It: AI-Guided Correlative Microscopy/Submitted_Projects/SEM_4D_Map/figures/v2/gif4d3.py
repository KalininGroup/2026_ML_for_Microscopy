"""Three SEM-only 4D maps in one GIF: top view (like the SEM image) -> tilt -> slow left-to-right pan, then back.
Grey = unsure; gold pins = where to measure next (largest unsure patches; brass: Task 3 sites without AFM)."""
import json, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import LightSource
from scipy import ndimage as ndi
from PIL import Image
GREY = np.array([0.80, 0.80, 0.80]); CUT = 20; STEP = 6
def blend(P, conf, c1, c0):
    rgb = np.where((P > 0.5)[..., None], np.array(c1), np.array(c0)); un = ndi.uniform_filter((~conf).astype(float), STEP) > 0.15
    return np.where(un[..., None], GREY, rgb)
def pins_unsure(conf, n):
    dens = ndi.gaussian_filter((~conf).astype(float), 30); dens[:60] = dens[-60:] = 0; dens[:, :60] = dens[:, -60:] = 0; P = []
    for _ in range(n):
        iy, ix = np.unravel_index(np.argmax(dens), dens.shape); P.append((iy, ix))
        yy, xx = np.ogrid[:1000, :1000]; dens[(yy - iy) ** 2 + (xx - ix) ** 2 < 180 ** 2] = 0
    return P
def prep(name, sig, colfn, pins, zasp=0.18):
    d = np.load(f'fourd_{name}.npz'); H = np.nan_to_num(d['H'], nan=float(np.nanmedian(d['H']))); H = ndi.gaussian_filter(H, sig)
    lo, hi = np.percentile(H[CUT:-CUT, CUT:-CUT], [0.5, 99.5]); H = np.clip(H, lo, hi) - lo; C = colfn(d)
    H = H[CUT:-CUT, CUT:-CUT]; C = C[CUT:-CUT, CUT:-CUT]
    Z = H[::STEP, ::STEP]; C = C[STEP // 2::STEP, STEP // 2::STEP][:Z.shape[0], :Z.shape[1]]; sh = LightSource(315, 45).hillshade(Z, vert_exag=2)[..., None]; C = np.clip(C * (0.7 + 0.4 * sh), 0, 1)
    y, x = np.mgrid[:Z.shape[0], :Z.shape[1]]
    P = [((py - CUT) / STEP, (px - CUT) / STEP) for py, px in pins(d) if CUT <= py < 1000 - CUT and CUT <= px < 1000 - CUT]
    return x, y, Z, C, P, zasp
W = prep('wire', 2, lambda d: blend(d['P'], d['conf'], (0.25, 0.5, 0.8), (0.95, 0.6, 0.3)), lambda d: pins_unsure(d['conf'], 4), 0.09)
Pp = prep('polymer', 3, lambda d: blend(d['P'], d['conf'], (0.46, 0.42, 0.69), (0.55, 0.80, 0.55)), lambda d: pins_unsure(d['conf'], 4))
bp = json.load(open('task3_plans.json'))['brass']['plan']
B = prep('brass', 2, lambda d: np.ones(d['H'].shape + (3,)) * np.array([0.72, 0.74, 0.82]),
         lambda d: [(c['y'] + c['size'] / 2, c['x'] + c['size'] / 2) for c in bp if c['source'] == 'BSD estimate' or c['incl'] > 0.05])
path = [(89, -90)] * 6 + [(89 - 54 * t, -90 + 25 * t) for t in np.linspace(0, 1, 20)] + [(35, -65 + 55 * t) for t in np.linspace(0, 1, 28)] + [(35, -10)] * 5
fr = []
import os
SEQ = path + path[::-1][1:-1]
if os.environ.get('TEST'): SEQ = [path[0], path[len(path) - 1]]
for el, az in SEQ:
    fig = plt.figure(figsize=(15, 4.8))
    for k, (x, y, Z, C, P, zasp) in enumerate([W, Pp, B]):
        ax = fig.add_axes([k / 3, 0, 1 / 3, 1], projection='3d'); ax.computed_zorder = False
        ax.plot_surface(x, y, Z, facecolors=C, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False, zorder=1)
        top = Z.max() * 1.35
        for py, px in P:
            iy, ix = int(round(py)), int(round(px)); z0 = Z[min(iy, Z.shape[0] - 1), min(ix, Z.shape[1] - 1)]
            ax.plot([px, px], [py, py], [z0, top], color='#B8860B', lw=2.5, zorder=10)
            ax.scatter([px], [py], [top], s=150, c='#F2C230', edgecolors='#7a5a00', linewidths=1.5, depthshade=False, zorder=11)
        ax.set_box_aspect((1, 1, zasp)); ax.view_init(elev=el, azim=az); ax.set_axis_off()
    fig.canvas.draw(); im = Image.frombuffer('RGBA', fig.canvas.get_width_height(), fig.canvas.buffer_rgba()).convert('RGB'); plt.close()
    w, h = im.size; fr.append(im.crop((0, int(h * 0.06), w, int(h * 0.94))).resize((1200, int(1200 * h * 0.88 / w))))
fr[0].save('/home/claude/g122fig/t_4d3_top.png'); fr[min(len(path) - 1, len(fr) - 1)].save('/home/claude/g122fig/t_4d3_still.png')
if os.environ.get('TEST'): raise SystemExit
q = [f.quantize(colors=128, method=Image.Quantize.MEDIANCUT) for f in fr]
q[0].save('/home/claude/g122fig/t_4d3.gif', save_all=True, append_images=q[1:], duration=120, loop=0); print(fr[0].size, len(fr))
