"""MD movie of one electron hit on the C next to Si (MACE-MP-0): three cases side by side, side view and top view."""
import numpy as np, subprocess, os, sys
from ase.io import read
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': ['Arial', 'Liberation Sans'], 'font.size': 20})
SI, KC = 110, 89
cases = [('returns', '14.0 eV: C returns'), ('inversion', '14.5 eV: Si–C bond inverts'), ('escape', '15.0 eV: C escapes')]
T = {k: read(f'in/{k}.extxyz', ':') for k, _ in cases}
n = min(len(v) for v in T.values()); DT = 5.0     # fs between saved frames
cell = T['returns'][0].cell.lengths()
c0 = T['returns'][0].positions[SI, :2].copy()       # fixed view centre: Si at t = 0
z0 = np.median(T['returns'][0].positions[:, 2])     # sheet height
def rel(p):
    d = p[:, :2] - c0; d -= np.round(d / cell[:2]) * cell[:2]; return d
def bonds(p, sym, r2):
    out = []
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if np.sum((p[i] - p[j]) ** 2) < r2[(sym[i], sym[j])]: out.append((i, j))
    return out
R2 = {('C', 'C'): 1.75 ** 2, ('C', 'Si'): 2.15 ** 2, ('Si', 'C'): 2.15 ** 2, ('Si', 'Si'): 2.6 ** 2}
os.makedirs('frames', exist_ok=True)
for f in range(n):
    fig, ax = plt.subplots(2, 3, figsize=(16, 9), gridspec_kw=dict(height_ratios=[1.15, 1]))
    for c, (k, title) in enumerate(cases):
        a = T[k][f]; p = a.positions.copy(); sym = a.get_chemical_symbols(); xy = rel(p); z = p[:, 2] - z0
        P = np.c_[xy, z]
        # side view: slab |y| < 2.2 A around the Si column
        m = np.abs(xy[:, 1]) < 2.2; idx = np.nonzero(m)[0]
        ax0 = ax[0, c]
        for i, j in bonds(P[idx], [sym[i] for i in idx], R2):
            ax0.plot(P[idx][[i, j], 0], P[idx][[i, j], 2], color='0.6', lw=2, zorder=1)
        for i in idx:
            col, s = ('tab:orange', 700) if i == SI else (('tab:red', 380) if i == KC else ('0.35', 250))
            ax0.scatter(P[i, 0], P[i, 2], s=s, c=col, edgecolor='k', zorder=3)
        if P[KC, 2] > 6.5:
            ax0.annotate('', xy=(P[KC, 0], 6.4), xytext=(P[KC, 0], 4.8), arrowprops=dict(arrowstyle='->', color='tab:red', lw=3))
            ax0.text(P[KC, 0] + 0.3, 5.3, f'C at {P[KC, 2]:.0f} Å', color='tab:red', fontsize=16)
        ax0.set_xlim(-6, 6); ax0.set_ylim(-4, 6.8); ax0.set_aspect('equal'); ax0.set_xticks([]); ax0.set_yticks([])
        ax0.set_title(title, fontsize=21, color={'returns': '0.3', 'inversion': 'tab:red', 'escape': 'k'}[k])
        if c == 0: ax0.set_ylabel('side view', fontsize=18)
        # top view (what the microscope sees)
        ax1 = ax[1, c]; m2 = np.max(np.abs(xy), 1) < 6.5; idx2 = np.nonzero(m2 & (np.abs(z) < 4))[0]
        Q = np.c_[xy, np.zeros(len(xy))]
        for i, j in bonds(P[idx2], [sym[i] for i in idx2], R2):
            ax1.plot(Q[idx2][[i, j], 0], Q[idx2][[i, j], 1], color='0.6', lw=2, zorder=1)
        for i in idx2:
            col, s = ('tab:orange', 500) if i == SI else (('tab:red', 260) if i == KC else ('0.35', 170))
            ax1.scatter(Q[i, 0], Q[i, 1], s=s, c=col, edgecolor='k', zorder=3)
        ax1.scatter([0], [0], s=900, facecolor='none', edgecolor='tab:orange', lw=2, ls='--', zorder=2)
        ax1.set_xlim(-6, 6); ax1.set_ylim(-5, 5); ax1.set_aspect('equal'); ax1.set_xticks([]); ax1.set_yticks([])
        if c == 0: ax1.set_ylabel('top view (as in STEM)', fontsize=18)
    fig.suptitle(f'MACE-MP-0: one electron hits the C next to Si (red), kicked toward the Si side    t = {f * DT:4.0f} fs', fontsize=21)
    fig.text(0.5, 0.01, 'orange = Si, dashed circle = Si position at t = 0, grey = C.  DFT-MD (Susi et al. 2014): C is recaptured up to 16.75 eV', ha='center', fontsize=15, color='0.3')
    plt.tight_layout(rect=(0, 0.03, 1, 0.95)); plt.savefig(f'frames/f{f:03d}.png', dpi=120); plt.close()
fps = 12
subprocess.run(f'ffmpeg -y -loglevel error -framerate {fps} -i frames/f%03d.png -vf "tpad=stop_mode=clone:stop_duration=2,scale=1920:-2,format=yuv420p" -c:v libx264 -preset veryfast -crf 20 -movflags +faststart g22_md_kicks.mp4', shell=True, check=True)
subprocess.run('ffmpeg -y -loglevel error -i g22_md_kicks.mp4 -vf "fps=10,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse" g22_md_kicks.gif', shell=True, check=True)
print('done', n, 'frames')
