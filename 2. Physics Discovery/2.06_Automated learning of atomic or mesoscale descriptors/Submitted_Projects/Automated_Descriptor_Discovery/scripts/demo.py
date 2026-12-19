#!/usr/bin/env python
"""End-to-end demo on one STM image (the notebook's setting: 48x48, x_Se=0.45, w0=0.55).

    python scripts/demo.py               # NN model (notebook)
    python scripts/demo.py --w1 0.25     # add next-nearest-neighbour interaction
    python scripts/demo.py --dwx 0.4     # add x/y anisotropy

Prints every decision the pipeline makes and writes figures/demo_*.png.
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
from isingdesc.inference import make_sample_set, Library, fit_params      # noqa: E402
from isingdesc.discovery import AutoCodebook                             # noqa: E402
from isingdesc.lattice import image_to_lattice                           # noqa: E402

FIG = os.path.join(os.path.dirname(__file__), '..', 'figures')
os.makedirs(FIG, exist_ok=True)


def draw_bins(ax_row, cb, hist, top=6):
    """Show the most frequent codebook bins as small site diagrams."""
    order = np.argsort(hist)[::-1][:top]
    r = max(max(abs(a), abs(b)) for a, b in cb.offsets)
    for ax, b in zip(ax_row, order):
        p = int(np.flatnonzero(cb.bins == b)[0])          # a representative pattern
        P = np.full((2 * r + 1, 2 * r + 1), np.nan)
        P[r, r] = p & 1
        for k, (dy, dx) in enumerate(cb.offsets, start=1):
            P[r + dy, r + dx] = (p >> k) & 1
        ax.imshow(P, cmap='coolwarm', vmin=0, vmax=1)
        ax.set_title(f'bin {b}: {100 * hist[b]:.1f}%', fontsize=8)
        ax.set_xticks([]); ax.set_yticks([])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--w0', type=float, default=0.55)
    ap.add_argument('--w1', type=float, default=0.0)
    ap.add_argument('--dwx', type=float, default=0.0)
    ap.add_argument('--noise', type=float, default=0.12)
    ap.add_argument('--seed', type=int, default=7)
    a = ap.parse_args()
    truth = dict(w0=a.w0, w1=a.w1, dwx=a.dwx)
    tag = 'nn' if not (a.w1 or a.dwx) else ('nnn' if a.w1 else 'aniso')

    print('1) simulate target and render STM image', truth)
    t = make_sample_set(truth, a.seed, noise=a.noise)[-1]
    img = t['image'].astype(float)

    print('2) unsupervised lattice + species detection')
    labels, info = image_to_lattice(img)
    print(f'   lattice basis (px): {np.round(info["basis"], 2).tolist()}, grid {labels.shape}, '
          f'species found by BIC: {info["n_species"]}, site accuracy vs truth: {(labels == t["true"]).mean():.4f}')

    print('3) Markov-blanket discovery (greedy CMH tests)')
    ac = AutoCodebook()
    cb = ac.fit(labels)
    for L in ac.blanket_log_:
        verdict = ('shrink phase: REMOVE' if L.get('phase') == 'shrink'
                   else ('ADD' if L['accepted'] else 'stop growing'))
        print(f'   offset {str(L["offset"]):9s} CMH={L["G"]:7.1f}  p={L["p"]:.2e}  '
              f'threshold={L["threshold"]:.1e}  -> {verdict}')
    print('4) symmetry discovery (tile randomisation tests on the blanket hull)')
    for T in ac.symmetry_log_:
        print(f'   M={T["M"].ravel().tolist()!s:16s} p={T["p"]:.4f}  -> {"accept" if T["accepted"] else "REJECT"}')
    print(f'   => blanket closed under accepted group: {cb.offsets}\n   => group order {len(ac.group_)}, {cb.n_bins} codebook bins')

    print('5) fit parameters against a simulation library (statistical distance)')
    names = ['w0'] + (['w1'] if a.w1 else []) + (['dwx'] if a.dwx else [])
    if len(names) == 1:
        grid = np.linspace(0, 1.2, 25)[:, None]
    else:
        g2 = np.linspace(-0.3, 0.3, 7) if names[1] == 'w1' else np.linspace(0, 0.6, 7)
        grid = np.array([(x, y) for x in np.linspace(0, 1.0, 11) for y in g2])
    lib = Library(grid, names, n_runs=2, seed=11, noise=a.noise, keep_images=False).build()
    est, s2 = fit_params(cb.histogram(labels), lib.histograms(cb.histogram), lib.grid)
    for n, e in zip(names, est):
        print(f'   {n}: true {truth[n]:.3f}   estimated {e:.3f}')

    fig = plt.figure(figsize=(12, 6.4))
    gs = fig.add_gridspec(2, 6)
    ax = fig.add_subplot(gs[0, 0:2]); ax.imshow(img, cmap='gray'); ax.set_title('simulated STM image')
    ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[0, 2:4]); ax.imshow(labels, cmap='coolwarm', interpolation='nearest')
    ax.set_title('detected species (unsupervised)'); ax.set_xticks([]); ax.set_yticks([])
    ax = fig.add_subplot(gs[0, 4:6])
    if len(names) == 1:
        ax.plot(grid[:, 0], s2, 'o-', color='#257de0', ms=4)
        ax.axvline(truth['w0'], color='#191919', ls='--', lw=1, label='true')
        ax.axvline(est[0], color='#f47230', ls=':', lw=2, label='estimate')
        ax.set(xlabel='$w_0$ ($k_BT$)', ylabel='$s^2$', title='statistical-distance landscape')
        ax.legend()
    else:
        u0, u1 = np.unique(grid[:, 0]), np.unique(grid[:, 1])
        im = ax.imshow(s2.reshape(len(u0), len(u1)).T, origin='lower', aspect='auto', cmap='Blues_r',
                       extent=[u0[0] - (u0[1] - u0[0]) / 2, u0[-1] + (u0[1] - u0[0]) / 2,
                               u1[0] - (u1[1] - u1[0]) / 2, u1[-1] + (u1[1] - u1[0]) / 2])
        ax.plot(est[0], est[1], 'o', mfc='none', mec='#f47230', ms=13, mew=2, label='estimate', clip_on=False)
        ax.plot(truth['w0'], truth[names[1]], '+', color='#191919', ms=10, mew=2, label='true', clip_on=False)
        ax.set(xlabel='$w_0$', ylabel=names[1], title='$s^2$ landscape'); ax.legend(); ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    draw_bins([fig.add_subplot(gs[1, k]) for k in range(6)], cb, cb.histogram(labels))
    fig.suptitle(f'auto codebook: {len(cb.offsets)} neighbours, |G| = {len(ac.group_)}, {cb.n_bins} bins '
                 f'(most frequent bins shown; red = Se, blue = Te)')
    fig.tight_layout()
    out = os.path.join(FIG, f'demo_{tag}.png')
    fig.savefig(out); print('   figure ->', out)


if __name__ == '__main__':
    main()
