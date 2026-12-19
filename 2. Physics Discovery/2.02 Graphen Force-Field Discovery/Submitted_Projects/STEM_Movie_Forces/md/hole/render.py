"""MACE beam-kick MD at a hole edge: the edge C bonded to Si (red) is hit at its threshold energy; side and top views."""
import numpy as np, subprocess, os
from ase.io import read
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
plt.rcParams.update({'font.family': ['Arial', 'Liberation Sans'], 'font.size': 20})
cases = [('edgeSi', 80, 68, 'Si on the hole edge: C hit with 13.75 eV'), ('innerSi', 81, 80, 'Si one row in: C hit with 13.38 eV')]
T = {k: read(f'{k}.extxyz', ':') for k, *_ in cases}
B = {k: read(f'../edge/hole_MACE_{k}.xyz') for k, *_ in cases}   # relaxed start (before the hit)
n = min(len(v) for v in T.values()); DT = 10.0
R2 = {('C', 'C'): 1.75 ** 2, ('C', 'Si'): 2.15 ** 2, ('Si', 'C'): 2.15 ** 2, ('Si', 'Si'): 2.6 ** 2}
def bonds(p, sym):
    d = ((p[:, None] - p[None]) ** 2).sum(-1); out = []
    for i in range(len(p)):
        for j in range(i + 1, len(p)):
            if d[i, j] < R2[(sym[i], sym[j])]: out.append((i, j))
    return out
os.makedirs('frames', exist_ok=True)
ref = {}
for k, si, kc, _ in cases:
    a = T[k][0]; ref[k] = (a.positions[si, :2].copy(), np.median(a.positions[:, 2]), a.cell.array[:2, :2])
def rel(k, p):
    c0, z0, C2 = ref[k]; d = p[:, :2] - c0; fr = np.linalg.solve(C2.T, d.T).T; fr -= np.round(fr); return fr @ C2, p[:, 2] - z0
for f in range(-3, n):                       # three still frames before the hit
    fi = max(f, 0)
    fig, ax = plt.subplots(2, 2, figsize=(16, 9.6), gridspec_kw=dict(height_ratios=[0.8, 1.15]))
    for c, (k, si, kc, title) in enumerate(cases):
        a = B[k] if f < 0 else T[k][fi]; sym = a.get_chemical_symbols(); xy, z = rel(k, a.positions)
        P = np.c_[xy, z]
        # side view: atoms within 2.2 A of the line through Si and the hit C (in-plane)
        u = xy[kc] / max(np.linalg.norm(xy[kc]), 1e-6) if f >= 0 else None
        a0 = T[k][0]; xy0, _ = rel(k, a0.positions); u = xy0[kc] / np.linalg.norm(xy0[kc]); w = np.array([-u[1], u[0]])
        s1 = xy @ u; s2 = xy @ w; idx = np.unique(np.r_[np.nonzero((np.abs(s2) < 2.2) & (np.abs(s1) < 7))[0], [si, kc]])   # always show Si and the hit C
        A0 = ax[0, c]
        S = np.c_[s1, np.zeros_like(s1), z]
        for i, j in bonds(S[idx][:, [0, 2]].copy() if False else np.c_[s1[idx], s2[idx], z[idx]], [sym[i] for i in idx]):
            A0.plot(s1[idx][[i, j]], z[idx][[i, j]], color='0.6', lw=2, zorder=1)
        for i in idx:
            col, s = ('#ff7f0e', 650) if i == si else (('#d62728', 380) if i == kc else ('0.35', 230))
            A0.scatter(s1[i], min(z[i], 6.6), s=s, c=col, edgecolor='k', zorder=3)
        if z[kc] > 6.6:
            A0.annotate('', xy=(s1[kc], 6.6), xytext=(s1[kc], 4.6), arrowprops=dict(arrowstyle='->', color='#d62728', lw=3))
            A0.text(s1[kc] + 0.35, 5.2, f'C at {z[kc]:.0f} Å', color='#d62728', fontsize=17)
        A0.set_xlim(-7, 7); A0.set_ylim(-1.5, 7.2); A0.set_aspect('equal'); A0.set_xticks([]); A0.set_yticks([])
        A0.set_title(title, fontsize=21)
        if c == 0: A0.set_ylabel('side view', fontsize=19)
        A1 = ax[1, c]; m = (np.max(np.abs(xy - np.array([-3.0, 0.0]) * 0), 1) < 9.5) & (np.abs(z) < 3.5); idx2 = np.nonzero(m)[0]
        for i, j in bonds(np.c_[xy[idx2], np.zeros(len(idx2))], [sym[i] for i in idx2]):
            A1.plot(xy[idx2][[i, j], 0], xy[idx2][[i, j], 1], color='0.6', lw=2, zorder=1)
        for i in idx2:
            col, s = ('#ff7f0e', 420) if i == si else (('#d62728', 260) if i == kc else ('0.35', 140))
            A1.scatter(xy[i, 0], xy[i, 1], s=s, c=col, edgecolor='k', zorder=3)
        A1.scatter(*xy0[kc], s=420, facecolor='none', edgecolor='#d62728', lw=2, ls='--', zorder=2)
        A1.set_xlim(-9.5, 9.5); A1.set_ylim(-8, 8); A1.set_aspect('equal'); A1.set_xticks([]); A1.set_yticks([])
        if c == 0: A1.set_ylabel('top view (as in STEM)', fontsize=19)
    t = 'before the hit' if f < 0 else f't = {(fi + 1) * DT:3.0f} fs'
    fig.suptitle(f'MACE-MP-0 at a 0.9 nm hole: the edge C bonded to Si (red) is knocked out    {t}', fontsize=21)
    fig.text(0.5, 0.012, 'orange = Si, grey = C, dashed red circle = where the C was.  Edge C far from Si need 14.9–16.8 eV.', ha='center', fontsize=16, color='0.3')
    plt.tight_layout(rect=(0, 0.03, 1, 0.96), h_pad=0.5); plt.savefig(f'frames/f{f + 3:03d}.png', dpi=120); plt.close()
subprocess.run('ffmpeg -y -loglevel error -framerate 8 -i frames/f%03d.png -vf "tpad=stop_mode=clone:stop_duration=2,scale=1920:-2,format=yuv420p" -c:v libx264 -preset veryfast -crf 20 -movflags +faststart g22_hole_kicks.mp4', shell=True, check=True)
subprocess.run('ffmpeg -y -loglevel error -i g22_hole_kicks.mp4 -vf "fps=8,scale=960:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=96[p];[b][p]paletteuse" g22_hole_kicks.gif', shell=True, check=True)
print('done', n + 3, 'frames')
