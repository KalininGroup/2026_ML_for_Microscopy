"""Teaching figures for the explainer (figures/explain_*.png). Plain matplotlib."""
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from tli import geometry, margin_inverse, TwinLitho, Process
from tli.bench import twins

FIG = ROOT / 'figures'
plt.rcParams.update({'font.size': 9, 'axes.titlesize': 9, 'axes.labelsize': 9,
                     'xtick.labelsize': 7, 'ytick.labelsize': 7, 'legend.fontsize': 7,
                     'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.titlelocation': 'left', 'legend.frameon': False,
                     'savefig.dpi': 300, 'savefig.bbox': 'tight'})
OURS, HOST, THR = '#1f5fbf', '#8c8c8c', '#d55e00'
MISSED, EXTRA = '#e69f00', '#0072b2'
nominal, shifted = twins()
P = nominal.process
EXT = (0, 40, 0, 40)


def clean(ax):
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def line_profile(widths_nm, centres_nm, n=1400, pitch=0.1):
    x = (np.arange(n) - n / 2) * pitch
    m = np.zeros(n)
    for c, w in zip(centres_nm, widths_nm):
        m[np.abs(x - c) < w / 2] = 1
    return x, m


def blur1d(dose, pitch, core=P.core, halo=P.halo, f=P.fraction):
    def g(s):
        r = int(4 * s / pitch); k = np.exp(-0.5 * (np.arange(-r, r + 1) * pitch / s) ** 2); return k / k.sum()
    return (1 - f) * np.convolve(dose, g(core), 'same') + f * np.convolve(dose, g(halo), 'same')


# ---------------------------------------------------------------- E1: the physics
def fig_physics():
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.4), gridspec_kw=dict(wspace=0.55))
    # (a) PSF
    r = np.linspace(0, 40, 400)
    core = (1 - P.fraction) * np.exp(-0.5 * (r / P.core) ** 2) / (2 * np.pi * P.core ** 2)
    halo = P.fraction * np.exp(-0.5 * (r / P.halo) ** 2) / (2 * np.pi * P.halo ** 2)
    ax = axes[0]
    ax.semilogy(r, core + halo, color='k', lw=1.5)
    ax.semilogy(r, core, color=OURS, ls='--', lw=1)
    ax.semilogy(r, halo, color=MISSED, ls='--', lw=1)
    ax.text(2.2, 3e-2, 'core: forward\nscatter, σ 1.1 nm\n82 % of energy', color=OURS, fontsize=7)
    ax.text(14, 2.5e-4, 'halo: σ 13 nm, 18 %', color='#a36f00', fontsize=7)
    ax.set_ylim(1e-6, 0.3); ax.set_xlim(0, 40)
    ax.set_xlabel('Distance from beam (nm)'); ax.set_ylabel('Exposure per unit dose (nm⁻²)')
    ax.set_title('a  Point-spread function')
    # (b) blur + threshold, thin vs wide line under uniform dose
    pitch = 0.1
    x, m = line_profile([1.5, 4.0], [-6, 6])
    e = blur1d(1.6 * m, pitch)
    ax = axes[1]
    ax.fill_between(x, 0, 1.6 * m, color='0.85', step='mid', label='dose (uniform 1.6)')
    ax.plot(x, e, color='k', lw=1.5, label='exposure after blur')
    ax.axhline(1, color=THR, lw=1, ls='--')
    ax.text(-11.5, 1.04, 'threshold', color=THR, fontsize=7, va='bottom')
    ax.text(-6, 1.72, '1.5 nm:\nno print', ha='center', fontsize=7)
    ax.text(6, 1.72, '4 nm:\nprints', ha='center', fontsize=7)
    ax.set_xlim(-12, 14); ax.set_ylim(0, 2.1)
    ax.set_xlabel('Position (nm)'); ax.set_ylabel('Dose / exposure (threshold = 1)')
    ax.set_title('b  Blur, then threshold')
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.3), ncol=1)
    # (c) proximity: same line, isolated vs in a dense array
    xi, mi = line_profile([2.0], [0])
    xd, md = line_profile([2.0] * 7, [-12, -8, -4, 0, 4, 8, 12])
    ax = axes[2]
    ax.plot(xi, blur1d(1.85 * mi, pitch), color=HOST, lw=1.5, label='isolated 2 nm line: misses threshold')
    ax.plot(xd, blur1d(1.85 * md, pitch), color='k', lw=1.2, label='same line and dose, dense array: prints')
    ax.axhline(1, color=THR, lw=1, ls='--')
    ax.set_xlim(-6, 6); ax.set_ylim(0, 1.6)
    ax.set_xlabel('Position (nm)'); ax.set_ylabel('Exposure')
    ax.set_title('c  Proximity effect')
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.3))
    return fig


# ---------------------------------------------------------------- E2: the 2D pipeline
def fig_pipeline():
    t = geometry('rings', 101, 80, 0.5)
    d = 1.6 * t
    e = nominal.forward(d)
    pr = e >= 1
    fig, axes = plt.subplots(1, 4, figsize=(7.2, 2.1), gridspec_kw=dict(wspace=0.15))
    axes[0].imshow(t, cmap='gray_r', extent=EXT, origin='lower'); axes[0].set_title('1  Target pattern')
    axes[1].imshow(d, cmap='magma', vmin=0, vmax=4, extent=EXT, origin='lower'); axes[1].set_title('2  Dose you write')
    axes[2].imshow(e, cmap='viridis', vmin=0, vmax=1.6, extent=EXT, origin='lower')
    axes[2].contour(e, levels=[1], colors=[THR], linewidths=0.8, extent=EXT, origin='lower')
    axes[2].set_title('3  Exposure')
    img = np.ones(t.shape + (3,))
    tb = t.astype(bool)
    img[tb & pr] = (0.75, 0.75, 0.75); img[tb & ~pr] = matplotlib.colors.to_rgb(MISSED); img[~tb & pr] = matplotlib.colors.to_rgb(EXTRA)
    axes[3].imshow(img, extent=EXT, origin='lower'); axes[3].set_title('4  Print vs target')
    for a in axes:
        clean(a)
    axes[0].plot([2, 12], [-1.5, -1.5], color='k', lw=2, clip_on=False); axes[0].text(7, -2.5, '10 nm', ha='center', va='top', fontsize=7, clip_on=False)
    fig.text(0.5, -0.06, 'Panel 3: orange contour = threshold (exposure 1).   Panel 4: grey correct, orange missed, blue extra.', fontsize=7, ha='center')
    return fig


# ---------------------------------------------------------------- E3: why squared error fails
def fig_loss():
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.5), gridspec_kw=dict(wspace=0.3, width_ratios=[1, 1.4]))
    E = np.linspace(0, 2.2, 400)
    ax = axes[0]
    ax.plot(E, (E - 1.4) ** 2, color=HOST, lw=1.5, label='host: (E − 1.4)²')
    k, m = 24, 0.1
    ax.plot(E, np.logaddexp(0, k * ((1 + m) - E)) / k, color=OURS, lw=1.5, label='ours: margin hinge')
    ax.axvline(1, color=THR, ls='--', lw=1)
    ax.text(1.03, 1.75, 'threshold', color=THR, fontsize=7)
    ax.annotate('already prints,\nstill penalised', xy=(1.9, 0.25), xytext=(1.45, 0.9), fontsize=7,
                arrowprops=dict(arrowstyle='->', lw=0.6, color=HOST), color='#6B6B6B')
    ax.set_xlabel('Exposure E of a pixel inside the target'); ax.set_ylabel('Penalty')
    ax.set_ylim(0, 2.0); ax.set_xlim(0, 2.2)
    ax.set_title('a  What each loss punishes')
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.28))
    # (b) a real held-out cross-section
    t = geometry('lines', 103, 80, 0.5)
    dh = nominal.inverse(t)[0]; do = margin_inverse(nominal, t)[0]
    eh, eo = nominal.forward(dh), nominal.forward(do)
    row = 40
    x = np.arange(80) * 0.5
    ax = axes[1]
    ax.fill_between(x, 0, t[row] * 1.6, color='0.9', step='mid', label='target lines')
    ax.plot(x, eh[row], color=HOST, lw=1.4, label='host exposure: prints nothing (IoU 0)')
    ax.plot(x, eo[row], color=OURS, lw=1.4, label='our exposure (IoU 0.99)')
    ax.axhline(1, color=THR, ls='--', lw=1)
    ax.axhspan(0.9, 1.1, color=THR, alpha=0.08, lw=0)
    ax.text(40.5, 1.0, 'threshold\n± margin', color=THR, fontsize=7, va='center')
    ax.set_xlim(0, 40); ax.set_ylim(0, 1.6)
    ax.set_xlabel('Position along one row (nm)'); ax.set_ylabel('Exposure')
    ax.set_title('b  Held-out thin lines (seed 103), one row')
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.28), ncol=1)
    return fig


# ---------------------------------------------------------------- E4: CNN training loop
def fig_cnn():
    fig, ax = plt.subplots(figsize=(7.2, 1.7))
    ax.set_xlim(0, 10); ax.set_ylim(-0.5, 2.1); ax.axis('off')
    boxes = [(0.1, 'Target\nmask'), (1.9, 'U-Net\n(learns)'), (3.7, 'Dose\nmap'),
             (5.5, 'Simulator in PyTorch\n(blur, drift, gain)'), (7.6, 'Margin loss\nvs threshold')]
    for x0, txt in boxes:
        w = 1.9 if 'Simulator' in txt else 1.5
        col = OURS if 'U-Net' in txt else ('#fde9d9' if 'loss' in txt else '#eeeeee')
        ax.add_patch(FancyBboxPatch((x0, 1.0), w, 0.9, boxstyle='round,pad=0.03', fc=col if col != OURS else '#dbe7f7',
                                    ec=OURS if 'U-Net' in txt else '0.5', lw=1))
        ax.text(x0 + w / 2, 1.45, txt, ha='center', va='center', fontsize=8)
    for a, b in [(1.6, 1.9), (3.4, 3.7), (5.2, 5.5), (7.4, 7.6)]:
        ax.annotate('', xy=(b, 1.45), xytext=(a, 1.45), arrowprops=dict(arrowstyle='->', lw=1))
    ax.annotate('', xy=(2.65, 0.95), xytext=(8.35, 0.95),
                arrowprops=dict(arrowstyle='->', lw=1, color=OURS, connectionstyle='arc3,rad=-0.2'))
    ax.text(5.5, -0.35, 'gradients flow back through the physics; no "correct dose" labels needed',
            ha='center', fontsize=8, color=OURS)
    return fig


# ---------------------------------------------------------------- E5: drift
def fig_drift():
    pitch = 0.1
    x, m = line_profile([2.0], [0])
    e = blur1d(2.6 * m, pitch)
    xs = x + 1.0
    fig, ax = plt.subplots(figsize=(3.5, 2.2))
    ax.fill_between(x, 0, m * 1.8, color='0.9', step='mid', label='target 2 nm line')
    ax.plot(x, e, color=OURS, lw=1.4, label='planned exposure')
    ax.plot(xs, e, color=MISSED, lw=1.4, ls='--', label='same dose, beam drifted 1 nm')
    ax.axhline(1, color=THR, lw=1, ls='--')
    ax.set_xlim(-4, 5); ax.set_ylim(0, 1.9)
    ax.set_xlabel('Position (nm)'); ax.set_ylabel('Exposure')
    ax.set_title('1 nm drift on a 2 nm line: IoU falls to ~0.3')
    ax.legend(loc='upper left', bbox_to_anchor=(0, -0.3))
    return fig


if __name__ == '__main__':
    for name, fn in [('explain_1_physics', fig_physics), ('explain_2_pipeline', fig_pipeline),
                     ('explain_3_loss', fig_loss), ('explain_4_cnn', fig_cnn), ('explain_5_drift', fig_drift)]:
        f = fn(); f.savefig(FIG / f'{name}.png'); plt.close(f); print('saved', name)
