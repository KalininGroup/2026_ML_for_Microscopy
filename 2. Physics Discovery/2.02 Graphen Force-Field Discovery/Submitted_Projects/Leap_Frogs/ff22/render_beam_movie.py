"""Turn a beam-driven MD run (beam_md.py output) into HAADF-like frames, a side-by-side video with the real movie, and
the simulated Si jump statistics.
Image model: incoherent HAADF, each atom a Gaussian (σ = 0.45 Å, probe + vibration) of height Z^1.7 (C 21, Si 89) on the
movie's pixel grid (0.1587 Å/px), plus a flat background and Poisson noise at roughly the movie's signal level; Si atoms
circled as in the real movie. Si jumps: Si positions of consecutive frames matched by nearest neighbour (atoms can be
deleted when sputtered, so indices are not stable); a jump is a move above 1.1 Å, as in the movie analysis.
Usage: render_beam_movie.py beam_md_<tag>_s<seed>.extxyz   (needs the movie data, data/get_data.py, and ffmpeg)
-> ../notebooks/assets/sim_movie.mp4, ../notebooks/assets/side_by_side.mp4, beam_md_<tag>_s<seed>_stats.json"""
import os, sys, json, subprocess, tempfile, numpy as np
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ase.io import read
from common import load, PX

src = sys.argv[1]; frames = read(src, ":")
HERE = os.path.dirname(os.path.abspath(__file__)); ASSETS = os.path.join(HERE, "..", "notebooks", "assets")
Z17 = {"C": 6 ** 1.7, "Si": 14 ** 1.7, "H": 1.0}; SIG = 0.45; rng = np.random.default_rng(0)

def image(a):
    L = a.cell.diagonal()[:2]; nx, ny = int(L[0] / PX), int(L[1] / PX)
    xs, ys = (np.arange(nx) + 0.5) * PX, (np.arange(ny) + 0.5) * PX; img = np.zeros((ny, nx))
    p = a.positions[:, :2] % L; amp = np.array([Z17[s] for s in a.get_chemical_symbols()])
    for (x, y), A in zip(p, amp):  # periodic images within 3 σ of the edges are folded in by wrapping offsets
        for dx in (-L[0], 0, L[0]):
            for dy in (-L[1], 0, L[1]):
                X, Y = x + dx, y + dy
                if -3 < X < L[0] + 3 and -3 < Y < L[1] + 3:
                    gx = np.exp(-0.5 * ((xs - X) / SIG) ** 2); gy = np.exp(-0.5 * ((ys - Y) / SIG) ** 2)
                    img += A * np.outer(gy, gx)
    img = img / Z17["C"] * 6.0 + 4.0  # ≈ 10 counts on a C, 4 background: noise level close to the movie
    return rng.poisson(img).astype(float)

def si_xy(a):
    s = np.array(a.get_chemical_symbols()) == "Si"; return a.positions[s, :2], a.cell.diagonal()[:2]

# jump statistics
moves = []
for f0, f1 in zip(frames[:-1], frames[1:]):
    p0, L = si_xy(f0); p1, _ = si_xy(f1)
    for p in p0:
        d = (p1 - p + L / 2) % L - L / 2; moves.append(float(np.min(np.linalg.norm(d, axis=1))) if len(p1) else np.inf)
moves = np.array(moves); n = len(moves)
stats = dict(source=os.path.basename(src), frames=len(frames), si_frames=n, p_jump_gt_1p1=float(np.mean(moves > 1.1)),
             p_clear_jump_1p1_2p9=float(np.mean((moves > 1.1) & (moves <= 2.9))), p_lost_gt_2p9=float(np.mean(moves > 2.9)),
             n_si_first=int(sum(np.array(frames[0].get_chemical_symbols()) == "Si")),
             n_atoms_first_last=[len(frames[0]), len(frames[-1])], movie_3f_jump_or_loss=0.192, movie_3f_clear_jump=0.151)
json.dump(stats, open(src.replace(".extxyz", "_stats.json"), "w"), indent=1); print(stats)

# frames: simulated, and side by side with the real movie
S, F = load(); lo, hi = np.percentile(S, [1, 99.7]); tmp = tempfile.mkdtemp(); nt = min(len(frames) - 1, len(S))
sim_imgs = [image(a) for a in frames[1:nt + 1]]; slo, shi = np.percentile(np.stack(sim_imgs), [1, 99.7])
for t in range(nt):
    fig, axs = plt.subplots(1, 2, figsize=(10.24, 5.4), dpi=100); fig.subplots_adjust(0.005, 0.005, 0.995, 0.93, 0.02)
    axs[0].imshow(np.clip((S[t] - lo) / (hi - lo), 0, 1), cmap="gray", interpolation="nearest")
    si = F[t][F[t][:, 2] == 1]; axs[0].scatter(si[:, 1], si[:, 0], s=110, facecolors="none", edgecolors="#f2a600", linewidths=1.2)
    axs[1].imshow(np.clip((sim_imgs[t] - slo) / (shi - slo), 0, 1), cmap="gray", interpolation="nearest", origin="lower")
    p, L = si_xy(frames[t + 1]); p = (p % L) / PX
    axs[1].scatter(p[:, 0], p[:, 1], s=110, facecolors="none", edgecolors="#f2a600", linewidths=1.2)
    for ax, ttl in zip(axs, ("experiment (Valleti et al. 2021)", "simulation (beam-driven MD, fine-tuned MACE)")):
        ax.axis("off"); ax.set_title(ttl, fontsize=11)
    fig.suptitle(f"frame {t + 1} / {nt}  ·  {t * 33.5 / 60:4.1f} min of beam", fontsize=11, y=0.995)
    fig.savefig(os.path.join(tmp, f"f{t:03d}.png")); plt.close(fig)
for name, vf in (("side_by_side.mp4", "scale=1024:-2"),):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "4", "-i", os.path.join(tmp, "f%03d.png"), "-vf", vf,
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "30", "-preset", "slow", "-movflags", "+faststart",
                    os.path.join(ASSETS, name)], check=True)
print("wrote", os.path.join(ASSETS, "side_by_side.mp4"))
