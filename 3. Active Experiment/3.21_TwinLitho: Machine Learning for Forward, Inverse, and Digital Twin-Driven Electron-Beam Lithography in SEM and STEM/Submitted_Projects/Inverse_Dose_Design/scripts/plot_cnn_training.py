"""Draw figures/cnn_training.png from results/cnn_training_curve.csv and
results/cnn_training_snapshots.npz (made by scripts/cnn_training_curve.py)."""
import sys, csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tli import metrics
from tli.bench import twins, SIZE

OURS, HOST = '#1f5fbf', '#8c8c8c'
MISSED, EXTRA = '#e69f00', '#0072b2'
plt.rcParams.update({'font.size': 12, 'axes.titlesize': 13, 'axes.labelsize': 12,
                     'xtick.labelsize': 11, 'ytick.labelsize': 11, 'legend.fontsize': 11,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'legend.frameon': False,
                     'savefig.dpi': 200, 'savefig.bbox': 'tight'})

nominal, _ = twins()
rows = list(csv.DictReader(open(ROOT / 'results/cnn_training_curve.csv')))
ep = np.array([int(r['epoch']) for r in rows])
loss = np.array([float(r['train_loss']) for r in rows])
val = np.array([float(r['val_IoU']) for r in rows])
host, solver = float(rows[0]['ref_host']), float(rows[0]['ref_solver'])
snap = np.load(ROOT / 'results/cnn_training_snapshots.npz')
SHOW = [1, 5, 25]
names = ['Lines', 'Dots', 'Rings']

fig = plt.figure(figsize=(14, 6.2))
left, right = fig.subfigures(1, 2, width_ratios=[1.15, 1], wspace=.02)
ax, ax2 = left.subplots(1, 2, gridspec_kw=dict(wspace=.38))
ax.semilogy(ep, loss, color=OURS, lw=2.2)
ax.set_xlabel('Epoch'); ax.set_ylabel('Training loss (log scale)')
ax.set_title('a  Training loss', pad=10)
ax2.plot(ep, val, color=OURS, lw=2.2, label='CNN')
ax2.plot(SHOW, val[np.array(SHOW) - 1], 'o', mfc='white', mec=OURS, mew=2, ms=8, label='epochs shown in c')
ax2.axhline(solver, color='k', ls='--', lw=1.2, label=f'margin solver ({solver:.2f})')
ax2.axhline(host, color=HOST, ls=':', lw=1.8, label=f'host baseline ({host:.2f})')
ax2.set_ylim(0, 1.02); ax2.set_xlabel('Epoch'); ax2.set_ylabel('Mean IoU, 36 unseen validation layouts')
ax2.set_title('b  Validation IoU', pad=10)
ax2.legend(loc='center right', fontsize=10)
right.suptitle('c  Printed result, validation layouts', x=.04, ha='left', fontsize=13, y=.985)
axs = right.subplots(3, 3, gridspec_kw=dict(hspace=.06, wspace=.06))
cmap = ListedColormap(['white', '#3a3a3a', MISSED, EXTRA])
ext = (0, SIZE * .5, 0, SIZE * .5)
for i, mask in enumerate(snap['masks']):
    for j, e in enumerate(SHOW):
        k = list(snap['epochs']).index(e)
        dose = snap['dose'][k, i]
        pr = nominal.forward(dose) >= 1
        m = mask > 0
        img = np.where(pr & m, 1, np.where(m, 2, np.where(pr, 3, 0)))
        a = axs[i, j]
        a.imshow(img, cmap=cmap, vmin=0, vmax=3, extent=ext, interpolation='nearest')
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values(): s.set_visible(True); s.set_color('#999')
        iou = metrics(pr, m, nominal.process.pitch)['IoU']
        a.text(1, 1.5, f'IoU {iou:.2f}', fontsize=10, bbox=dict(fc='white', ec='none', pad=1))
        if i == 0: a.set_title(f'epoch {e}', loc='center', fontsize=12)
        if j == 0: a.set_ylabel(names[i])
fig.legend(handles=[Patch(color='#3a3a3a', label='printed, correct'), Patch(color=MISSED, label='missed'),
                    Patch(color=EXTRA, label='extra')], loc='lower center', ncol=3, bbox_to_anchor=(.78, -.06))
fig.savefig(ROOT / 'figures/cnn_training.png')
print('ok')
