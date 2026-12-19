"""Whole real maps of WM0.8PTD: surface at zero force by the joint network, refused pixels in orange, and which areas are soft. Usage: python map_figure.py height.npz weights/limits.json maps.png"""
import json, sys, numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
K = np.load(sys.argv[1]); lim = json.load(open(sys.argv[2]))['A.pt']['limit']; plt.rcParams.update({'font.size': 10, 'text.color': '#191919'}); f, ax = plt.subplots(2, 3, figsize=(11.5, 7.4))
for row, (n, t) in enumerate((('wm08_10.nhf', '10 kHz'), ('wm08_18.nhf', '18 kHz'))):
    n = next(k.split('|')[0] for k in K.files if n.split('_')[1].split('.')[0] in ('10', '18') and (k.startswith(n) or ('10kHz' in k if row == 0 else 'SP0.06' in k))); z = K[n + '|surface']; z = z - np.median(z, 1, keepdims=True); soft = K[n + '|soft']; no = K[n + '|sigma'] > lim; lo, hi = np.percentile(z[~no], [2, 98]); cm = matplotlib.colormaps['Blues_r'].copy(); cm.set_bad('#f47230')
    im = ax[row, 0].imshow(np.where(no, np.nan, z), cmap=cm, vmin=lo, vmax=hi); ax[row, 0].set_title('%s: surface at zero force (nm)\n%.0f %% refused, orange' % (t, 100 * no.mean()), loc='left', fontsize=10); f.colorbar(im, ax=ax[row, 0], fraction=.046)
    im = ax[row, 1].imshow(K[n + '|sigma'], cmap='Blues', vmin=0, vmax=10); ax[row, 1].set_title('expected error of first touch (samples)\nrefused above %.1f' % lim, loc='left', fontsize=10); f.colorbar(im, ax=ax[row, 1], fraction=.046)
    ax[row, 2].imshow(soft, cmap=matplotlib.colors.ListedColormap(['#efefef', '#6aabf1']), interpolation='nearest'); ax[row, 2].set_title('soft areas in blue\nrefused: soft %.0f %%, stiff %.0f %%' % (100 * no[soft].mean(), 100 * no[~soft].mean()), loc='left', fontsize=10); print(t, 'refused %.1f %%, soft %.1f, stiff %.1f' % (100 * no.mean(), 100 * no[soft].mean(), 100 * no[~soft].mean()))
for a in ax.ravel(): a.set_xticks([]); a.set_yticks([])
plt.tight_layout(); plt.savefig(sys.argv[3], dpi=95)
