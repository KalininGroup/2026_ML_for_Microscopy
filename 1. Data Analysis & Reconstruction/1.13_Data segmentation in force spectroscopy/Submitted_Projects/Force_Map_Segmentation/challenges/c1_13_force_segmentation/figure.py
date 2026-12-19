"""Two figures from FORCE_OUT/regions_N.npz and results/disc_count.json (written by count_discs.py).
c113.png: slope map, the global threshold and our regions for the TEST map of each kind with the lowest share of discs found (20 um PS-LDPE, 5 um PS-LDPE, SBS-PS), so the worst and not the best.
all_maps.png: slope and regions of all ten maps."""
import json, os, sys, numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE + '/forcelib')
from fio import OUT
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
COL = ('#3b6fb6', '#d9d9d9', '#d7301f', '#f2b632'); R = json.load(open(HERE + '/results/disc_count.json'))['maps']; Z = [np.load(OUT + '/regions_%d.npz' % r['map']) for r in R]


def slope(a, i):
    s = Z[i]['slope']; k = Z[i]['kind']; b = s[(k != 1) & np.isfinite(s)]; u = float(Z[i]['um']); h = a.imshow(s, cmap='gray', vmin=np.percentile(b, 1), vmax=np.median(b) + .4, interpolation='nearest', extent=(0, u, u, 0)); a.set_xticks([0, u]); a.set_yticks([]); return h

def kinds(a, i): a.imshow(Z[i]['kind'], cmap=ListedColormap(COL), vmin=-.5, vmax=3.5, interpolation='nearest', extent=(0, float(Z[i]['um']),) * 2); a.set_xticks([]); a.set_yticks([])

def label_(r): return 'map %d, %g um %s' % (r['map'], r['size_um'], r['use'].replace(', ', ' (') + ')')


def legend(f, y): f.legend(handles=[plt.Rectangle((0, 0), 1, 1, fc=c, ec='0.5', label=n) for c, n in zip(COL, ('soft matrix', 'large stiff areas', 'discs', 'fibres (in SBS-PS: fine texture)'))], loc='lower center', ncol=4, fontsize=12, frameon=False, bbox_to_anchor=(.5, y))


T = [r for r in R if r['use'] != 'PS-LDPE, tuning' and r['by_eye'] >= 5]; G = [[r for r in T if r['use'].startswith('PS') and r['size_um'] == 20], [r for r in T if r['use'].startswith('PS') and r['size_um'] == 5], [r for r in T if r['use'].startswith('SBS')]]
show = [min(g, key=lambda r: r['found'] / r['by_eye']) for g in G]; fig, ax = plt.subplots(3, 3, figsize=(13, 14.2))
for a, r in zip(ax, show):
    i = r['map']; h = slope(a[0], i); plt.colorbar(h, ax=a[0], fraction=.046).set_label('slope (1 = rigid)'); a[0].set_title(label_(r) + '\nin-contact slope, bright = stiff', fontsize=11); a[0].set_xlabel('um')
    a[1].imshow(Z[i]['stiff'], cmap=ListedColormap([COL[0], COL[2]]), interpolation='nearest'); a[1].set_title('one threshold for the whole map\n%d of %d found, %d invented' % (r['threshold']['found'], r['by_eye'], r['threshold']['invented']), fontsize=11); kinds(a[2], i); a[2].set_title('compared with the matrix beside\n%d of %d found, %d invented' % (r['found'], r['by_eye'], r['invented']), fontsize=11)
    for b in a[1:]: b.set_xticks([]); b.set_yticks([])
fig.tight_layout(rect=(0, .03, 1, 1)); legend(fig, 0); fig.savefig(HERE + '/c113.png', dpi=80); plt.close()
fig, ax = plt.subplots(4, 5, figsize=(22, 19.5))
for j, r in enumerate(R):
    a, b = ax[2 * (j // 5), j % 5], ax[2 * (j // 5) + 1, j % 5]; slope(a, r['map']); kinds(b, r['map']); a.set_title(label_(r), fontsize=12); b.set_title('by eye %d: found %d, missed %d, invented %d' % (r['by_eye'], r['found'], r['missed'], r['invented']), fontsize=12)
fig.tight_layout(rect=(0, .025, 1, 1)); legend(fig, 0); fig.savefig(HERE + '/all_maps.png', dpi=75); print('wrote c113.png (maps %s) and all_maps.png' % [r['map'] for r in show])
