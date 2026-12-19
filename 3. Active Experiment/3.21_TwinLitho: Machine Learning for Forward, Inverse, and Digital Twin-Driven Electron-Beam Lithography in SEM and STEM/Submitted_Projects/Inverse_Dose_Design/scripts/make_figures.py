"""Draw the figures in figures/ from results/ and the solvers. Plain matplotlib."""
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
from tli import geometry, metrics, margin_inverse, TwinLitho
from tli.bench import read_csv, twins, SIZE
from tli.shift import calibration_pattern, calibrate

FIG = ROOT / 'figures'
FIG.mkdir(exist_ok=True)
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 8,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'legend.frameon': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})

OURS = '#1f5fbf'      # focal colour: our methods
HOST = '#8c8c8c'      # host baselines
ORACLE = '#4d4d4d'
MISSED, EXTRA = '#e69f00', '#0072b2'   # orange / blue, colour-vision safe

nominal, shifted = twins()
EXT = (0, SIZE * 0.5, 0, SIZE * 0.5)


def method_rows(rows, split, method):
    return [r for r in rows if r['split'] == split and r['method'] == method]


# ------------------------------------------------------------------ figure 1
def fig_benchmark(rows):
    order = [('Uniform', 'Uniform dose', HOST, 'o'),
             ('Physics 35', 'Host physics (35 steps)', HOST, 's'),
             ('Host ML (reference CSV)', 'Host ridge ML', HOST, '^'),
             ('Host ML + refine 5 (reference CSV)', 'Host ML + refine', HOST, 'v'),
             ('Margin L-BFGS', 'Margin solver (ours)', OURS, 'o'),
             ('CNN (physics loss)', 'Physics-loss CNN (ours)', OURS, 's'),
             ('CNN + margin refine 20', 'CNN + refine (ours)', OURS, 'D'),
             ('Margin calibrated (1 test print)', 'Margin + 1 test print (ours)', OURS, 'P'),
             ('Oracle: margin with true process', 'Oracle: true process known', ORACLE, 'x')]
    splits = ['Held-out layouts', 'Unseen bowties', 'Process shift']
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.0), sharey=True, gridspec_kw=dict(wspace=0.06))
    rng = np.random.default_rng(0)
    for ax, split in zip(axes, splits):
        for i, (m, label, col, mk) in enumerate(order):
            d = method_rows(rows, split, m)
            y = len(order) - 1 - i
            if not d:
                ax.text(0.02, y, 'n/a', va='center', fontsize=7, color='#6B6B6B')
                continue
            iou = np.array([r['IoU'] for r in d])
            ax.scatter(iou, y + rng.uniform(-0.18, 0.18, len(iou)), s=7, color=col, alpha=0.35, lw=0)
            ax.scatter(iou.mean(), y, s=38, color=col, marker=mk, zorder=3,
                       edgecolor='white' if mk != 'x' else None, linewidth=0.5)
            ax.text(min(iou.mean() + 0.04, 0.92), y + 0.3, f'{iou.mean():.2f}', fontsize=7, color=col if col != HOST else '#6B6B6B')
        ax.set_xlim(-0.03, 1.03)
        ax.set_ylim(-0.7, len(order) - 0.3)
        ax.set_title(f'{split} (n = {len(method_rows(rows, split, "Uniform"))})')
        ax.set_xlabel('IoU, printed vs target')
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([o[1] for o in order][::-1])
    fig.suptitle('Our solvers lift IoU on every split; one test print nearly fixes the process shift',
                 x=0.0, ha='left', fontsize=9, y=1.02)
    return fig


# ------------------------------------------------------------------ figure 2
def error_rgb(printed, target):
    img = np.ones(target.shape + (3,))
    t, p = target.astype(bool), printed.astype(bool)
    img[t & p] = (0.75, 0.75, 0.75)
    img[t & ~p] = matplotlib.colors.to_rgb(MISSED)
    img[~t & p] = matplotlib.colors.to_rgb(EXTRA)
    return img


def fig_examples(rows):
    held = method_rows(rows, 'Held-out layouts', 'Margin L-BFGS')
    worst = min(held, key=lambda r: r['IoU'])
    cases = [('rings', 100, 'Held-out ring array'), ('bowtie', 205, 'Unseen bowtie'),
             (worst['family'], worst['seed'], f'Worst held-out ({worst["family"]})')]
    fig, axes = plt.subplots(3, 5, figsize=(7.2, 4.6), gridspec_kw=dict(wspace=0.08, hspace=0.32))
    for r, (fam, seed, label) in enumerate(cases):
        t = geometry(fam, seed, SIZE, 0.5)
        dh = nominal.inverse(t)[0]
        do = margin_inverse(nominal, t)[0]
        ph, po = nominal.forward(dh) >= 1, nominal.forward(do) >= 1
        ih, io = metrics(ph, t, .5)['IoU'], metrics(po, t, .5)['IoU']
        panels = [(t, 'Target', 'gray_r', None), (dh, 'Host dose', 'magma', 4),
                  (error_rgb(ph, t), f'Host print, IoU {ih:.2f}', None, None),
                  (do, 'Our dose', 'magma', 4), (error_rgb(po, t), f'Our print, IoU {io:.2f}', None, None)]
        for c, (img, title, cmap, vmax) in enumerate(panels):
            ax = axes[r, c]
            im = ax.imshow(img, cmap=cmap, vmin=0, vmax=vmax, extent=EXT, origin='lower', interpolation='nearest')
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(False)
            ax.set_title(title, fontsize=8)
            if c == 0:
                ax.set_ylabel(label, fontsize=8)
        if r == 0:
            dose_im = im
    axes[2, 0].plot([2, 12], [2.5, 2.5], color='k', lw=2)
    axes[2, 0].text(7, 4, '10 nm', ha='center', fontsize=7)
    cax = fig.add_axes([0.92, 0.12, 0.012, 0.25])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap='magma', norm=plt.Normalize(0, 4)), cax=cax)
    cb.set_label('Dose (threshold units)', fontsize=7); cb.ax.tick_params(labelsize=7)
    fig.legend(handles=[Patch(color=(0.75, 0.75, 0.75), label='printed, correct'),
                        Patch(color=MISSED, label='missed (target not printed)'),
                        Patch(color=EXTRA, label='extra (printed outside target)')],
               loc='lower center', ncol=3, bbox_to_anchor=(0.5, -0.04), fontsize=7)
    fig.suptitle('Thresholded margin loss prints fine features the squared-error baseline loses',
                 x=0.12, ha='left', fontsize=9, y=0.98)
    return fig


# ------------------------------------------------------------------ figure 3
def fig_shift(rows):
    pat = calibration_pattern()
    dose = margin_inverse(nominal, pat)[0]
    observed = shifted.forward(dose) >= 1
    fit, fit_iou = calibrate(nominal.process, observed, dose)
    val = list(csv.DictReader(open(ROOT / 'results/process_shift_validation.csv')))
    fig = plt.figure(figsize=(7.2, 2.5))
    gs = fig.add_gridspec(1, 4, width_ratios=[1, 1, 0.15, 2.0], wspace=0.15)
    a0, a1, a2 = fig.add_subplot(gs[0]), fig.add_subplot(gs[1]), fig.add_subplot(gs[3])
    a0.imshow(pat, cmap='gray_r', extent=EXT, origin='lower'); a0.set_title('Calibration pattern', fontsize=8)
    a1.imshow(error_rgb(observed, pat), extent=EXT, origin='lower')
    a1.set_title('Its print on shifted process', fontsize=8)
    for a in (a0, a1):
        a.set_xticks([]); a.set_yticks([])
        for s in a.spines.values():
            s.set_visible(False)
    fig.text(0.13, -0.02, f'fit: drift ({fit.dx - nominal.process.dx:+d}, {fit.dy - nominal.process.dy:+d}) px, '
                   f'gain {fit.gain:.3f}, core {fit.core:.2f} nm\ntrue: drift (+2, +1) px, gain 0.870, core 1.35 nm',
            fontsize=7, va='top')
    labels = ['Nominal plan', 'Robust ensemble', 'Calibrated (1 test print)', 'Oracle']
    keys_val = ['nominal', 'robust', 'calibrated', 'oracle']
    keys_test = ['Margin L-BFGS', 'Margin robust (prior ensemble)', 'Margin calibrated (1 test print)',
                 'Oracle: margin with true process']
    cols = [HOST, HOST, OURS, ORACLE]
    x = np.arange(len(labels))
    v = [np.mean([float(r['IoU']) for r in val if r['method'] == k]) for k in keys_val]
    t = [np.mean([r['IoU'] for r in method_rows(rows, 'Process shift', k)]) for k in keys_test]
    a2.bar(x - 0.2, v, 0.38, color=cols, alpha=0.45, label='validation: 8 prior shifts x 12 layouts')
    a2.bar(x + 0.2, t, 0.38, color=cols, label='host shifted process, 12 layouts')
    for xi, (vi, ti) in enumerate(zip(v, t)):
        a2.text(xi - 0.2, vi + 0.02, f'{vi:.2f}', ha='center', fontsize=7)
        a2.text(xi + 0.2, ti + 0.02, f'{ti:.2f}', ha='center', fontsize=7)
    a2.set_xticks(x); a2.set_xticklabels(['Nominal\nplan', 'Robust\nensemble', '1 test\nprint', 'Oracle'])
    a2.set_ylim(0, 1.0); a2.set_ylabel('Mean IoU')
    a2.legend(loc='upper left', bbox_to_anchor=(0, -0.28), fontsize=7, ncol=1)
    a2.set_title('Drift is not averageable; measuring it once is enough', fontsize=9)
    return fig


# ------------------------------------------------------------------ figure 4
def fig_mc():
    rad = list(csv.DictReader(open(ROOT / 'results/mc_psf_radial.csv')))
    summ = list(csv.DictReader(open(ROOT / 'results/mc_psf.csv')))
    fig, ax = plt.subplots(figsize=(3.5, 2.7))
    cols = {'10.0': '#9ecae1', '30.0': OURS, '100.0': '#08306b'}
    for E in ('10.0', '30.0', '100.0'):
        d = [r for r in rad if r['E0_keV'] == E]
        r_mid = np.sqrt([float(x['r_lo_nm']) * float(x['r_hi_nm']) for x in d])
        dens = np.array([float(x['density_per_nm2']) for x in d])
        ok = dens > 0
        ax.loglog(r_mid[ok], dens[ok], color=cols[E], lw=1.5)
        s = next(x for x in summ if x['E0_keV'] == E)
        pos = {'10.0': (1.4e3, 1e-6), '30.0': (1.1e4, 1e-8), '100.0': (6e4, 2e-11)}[E]
        ax.text(*pos, f'{float(E):.0f} keV\n$\\eta_E$={float(s["eta_E"]):.2f}',
                fontsize=7, color=cols[E] if E != '10.0' else '#3b7fb0', va='center')
    # TwinLitho preset halo: fraction 0.18 of the dose in a 2D Gaussian, sigma 13 nm
    r = np.geomspace(1, 200, 100)
    f = 0.18 / (1 - 0.18)    # backscatter energy per unit forward energy
    ax.loglog(r, f * np.exp(-0.5 * (r / 13) ** 2) / (2 * np.pi * 13 ** 2), color=MISSED, lw=1.5, ls='--')
    ax.text(70, 2e-5, 'benchmark halo\n(13 nm, 18 %)', color='#a36f00', fontsize=7)
    ax.axvspan(1, 20, color='0.92', zorder=0)
    ax.text(1.5, 2e-12, '40 nm\nfield', fontsize=7, color='#6B6B6B')
    ax.set_xlim(1, 3e5); ax.set_ylim(1e-13, 1e-3)
    ax.set_xlabel('Distance from beam (nm)')
    ax.set_ylabel('Backscatter energy into resist\n(per nm², per unit forward)')
    ax.set_title('Si substrate backscatter spreads over µm,\nnot 13 nm (Monte Carlo, 100k e⁻)', fontsize=9)
    return fig


if __name__ == '__main__':
    rows = read_csv(ROOT / 'results/benchmark.csv')
    for name, fn in [('fig1_benchmark', lambda: fig_benchmark(rows)), ('fig2_examples', lambda: fig_examples(rows)),
                     ('fig3_process_shift', lambda: fig_shift(rows)), ('fig4_mc_halo', fig_mc)]:
        f = fn()
        f.savefig(FIG / f'{name}.png')
        plt.close(f)
        print('saved', name)
