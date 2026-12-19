"""Create the English benchmark summary from stored evaluation tables."""
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
table = pd.read_csv(root / 'results' / 'recomputed' / 'summary.csv')
budget = pd.read_csv(root / 'results' / 'recomputed' / 'budgets.csv')
adaptive = table.set_index('method').loc['adaptive']

plt.rcParams.update({'font.family': 'DejaVu Sans', 'font.size': 10, 'pdf.fonttype': 42})
fig = plt.figure(figsize=(11.7, 8.3), facecolor='white')
fig.text(.07, .94, 'ADAPTIVE SE', fontsize=12, weight='bold', color='#00786d')
fig.text(.07, .89, 'Carbide area fraction from SEM views', fontsize=23, weight='bold', color='#122f41')
fig.text(.07, .84, 'Three specimen-held-out folds  |  12 regions  |  20 training seeds', fontsize=11, color='#405d70')

cards = [
    ('AREA-FRACTION MAE', f"{adaptive['mae_pp_mean']:.2f} pp"),
    ('MEAN SEGMENTATION IoU', f"{adaptive['iou_mean']:.3f}"),
    ('ACCEPTED COVERAGE', '100%'),
    ('RELATIVE SCAN COST', '1.0625x'),
]
for i, (label, value) in enumerate(cards):
    x = .07 + i * .23
    fig.add_artist(plt.Rectangle((x, .70), .21, .10, transform=fig.transFigure,
                                 facecolor='#eef6f3', edgecolor='none'))
    fig.text(x + .012, .765, label, fontsize=8, weight='bold', color='#405d70')
    fig.text(x + .012, .72, value, fontsize=20, weight='bold', color='#122f41')

ax = fig.add_axes([.09, .29, .53, .34])
for key, color, marker, label in [
    ('cap', '#00786d', 'D', 'Threshold-capped SE'),
    ('exact', '#122f41', 'o', 'Exactly k SE views per specimen'),
    ('uniform', '#597a91', 's', 'Uniform subset by k'),
]:
    rows = budget[budget.method == key].drop_duplicates('relative_cost_mean')
    ax.plot(rows.relative_cost_mean, rows.mae_pp_mean, marker=marker, linewidth=2,
            markersize=6, color=color, label=label)
ax.set_xlabel('Relative dwell-based scan cost')
ax.set_ylabel('Mean area-fraction MAE (pp)')
ax.set_xlim(.95, 2.05)
ax.set_ylim(2.1, 7.2)
ax.grid(axis='y', alpha=.22)
ax.spines[['top', 'right']].set_visible(False)
ax.legend(frameon=False, fontsize=8, loc='upper left')

fig.text(.68, .59, 'Main routing rule', fontsize=13, weight='bold', color='#122f41')
rule = [
    'Start with low-dwell BSE.',
    'If A–B fraction gap <= 10 pp: use B.',
    'Otherwise, if sensitivity <= 5 pp: use A.',
    'Otherwise: request low-dwell SE and use C.',
]
for i, line in enumerate(rule):
    fig.text(.68, .54 - i * .047, line, fontsize=9, color='#405d70')
fig.text(.68, .29, 'A: fixed BSE predictor\nB: BSE logistic model\nC: BSE + SE logistic model',
         fontsize=9, color='#122f41', linespacing=1.6)

fig.text(.07, .15, 'Evaluation outputs: results/recomputed/  |  Run: python code/run.py data/processed --out results/new_run',
         fontsize=8, color='#405d70')
fig.text(.07, .11, 'Image data: Bachmann et al., Zenodo 21931379, CC BY 4.0.',
         fontsize=8, color='#405d70')

out = root / 'reports'
out.mkdir(exist_ok=True)
fig.savefig(out / 'Adaptive_SE_Benchmark_English.pdf', bbox_inches='tight')
fig.savefig(out / 'Adaptive_SE_Benchmark_English.png', dpi=170, bbox_inches='tight')
plt.close(fig)
print(out / 'Adaptive_SE_Benchmark_English.pdf')
