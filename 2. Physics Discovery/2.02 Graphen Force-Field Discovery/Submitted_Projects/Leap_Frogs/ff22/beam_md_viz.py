"""Movie of one beam-driven MD run (beam_md.py), next to the real STEM movie at the same scale.

  python beam_md_viz.py beam_md_<tag>_s<seed>.extxyz [out.mp4]      (the .json log must lie next to the .extxyz)

Left: experiment, a crop of the same size as the simulation cell. Middle: the simulated cell as a HAADF-like image
(as in render_beam_movie.py). Right: the same cell as a ball-and-stick model (top view). Marked per frame: the C atoms the beam hit
(log of beam_md.py), sputtered atoms, Si jumps (> 1.1 A, nearest-Si matching) and C atoms with fewer than 3 bonds.
ONLY=<frame> writes one PNG instead of the movie.
"""
import os, sys, json, subprocess, tempfile, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection, PatchCollection
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
from ase.io import read
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree
from ase.neighborlist import neighbor_list
from common import load, PX

src = sys.argv[1]; out = sys.argv[2] if len(sys.argv) > 2 else os.path.basename(src).replace(".extxyz", "_viz.mp4")
frames = read(src, ":"); log = json.load(open(src.replace(".extxyz", ".json")))
L = frames[0].cell.diagonal()[:2]; nx, ny = int(L[0] / PX), int(L[1] / PX)
Z17 = {"C": 6 ** 1.7, "Si": 14 ** 1.7, "H": 1.0}; SIG = 0.45; rng = np.random.default_rng(0)
ORANGE, BLUE, RED = "#f2a600", "#2a9df4", "#e03131"

def sym(a): return np.array(a.get_chemical_symbols())

def image(a):  # same image model as render_beam_movie.py
    xs, ys = (np.arange(nx) + 0.5) * PX, (np.arange(ny) + 0.5) * PX; img = np.zeros((ny, nx))
    for (x, y), s in zip(a.positions[:, :2] % L, sym(a)):
        for dx in (-L[0], 0, L[0]):
            for dy in (-L[1], 0, L[1]):
                X, Y = x + dx, y + dy
                if -3 < X < L[0] + 3 and -3 < Y < L[1] + 3:
                    img += Z17[s] * np.outer(np.exp(-0.5 * ((ys - Y) / SIG) ** 2), np.exp(-0.5 * ((xs - X) / SIG) ** 2))
    return rng.poisson(img / Z17["C"] * 6.0 + 4.0).astype(float)

def bonds(a):  # bond segments inside the cell and the number of bonds per atom
    i, j, D = neighbor_list("ijD", a, 2.3); s = sym(a)
    ok = (np.linalg.norm(D, axis=1) < np.where((s[i] == "Si") | (s[j] == "Si"), 2.3, 1.85))
    i, j, D = i[ok], j[ok], D[ok]; nb = np.bincount(i, minlength=len(a)); p = a.positions[:, :2] % L
    direct = np.linalg.norm((p[j] - p[i]) - D[:, :2], axis=1) < 1e-3
    seg = np.concatenate([np.stack([p[i], p[j]], axis=1)[direct & (i < j)],            # bonds inside the cell
                          np.stack([p[i], p[i] + D[:, :2]], axis=1)[~direct]])       # bonds across the cell edge (clipped)
    return seg, nb

def balls(ax, xy, r, col, light, z):  # shaded discs of radius r (A): body, lighter upper-left part, highlight
    for off, rr, fc, al, ec in ((0, 1.0, col, 1, "#16181c"), (0.22, 0.62, light, 0.6, "none"), (0.36, 0.22, "white", 0.85, "none")):
        ax.add_collection(PatchCollection([Circle((x - off * r, y + off * r), rr * r) for x, y in xy], facecolor=fc, edgecolor=ec,
                                          linewidth=0.5, alpha=al, zorder=z + off))

def si_moves(a0, a1):  # per Si of a0: start, min-image vector to the nearest Si of a1
    p0, p1 = a0.positions[sym(a0) == "Si", :2], a1.positions[sym(a1) == "Si", :2]; res = []
    for p in p0:
        if len(p1) == 0: continue
        d = (p1 - p + L / 2) % L - L / 2; res.append((p % L, d[np.argmin(np.linalg.norm(d, axis=1))]))
    return res

# experiment: a crop of the simulation's size with many Si and little contamination or hole; or, with FILM_MAP (the
# film_start_map.npz of film_start.py), exactly the film region the start structure was taken from, warped into the cell
S, F = load(); H, W = S.shape[1:]; nt = min(len(frames) - 1, len(S)); FMAP = os.environ.get("FILM_MAP")
if FMAP:
    mp = np.load(FMAP); to0 = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "track.npz"), allow_pickle=True)["to0"]
    g0 = np.stack([mp["row_A"], mp["col_A"]], -1); gtree = cKDTree(g0.reshape(-1, 2))
    def film_panel(t):  # frame t (0-based) of the film in cell coordinates, and its Si there
        M = to0[t]; g = (g0 - M[2]) @ np.linalg.inv(M[:2]); img = map_coordinates(S[t].astype(float), [g[..., 0] / PX, g[..., 1] / PX], order=1, cval=np.nan)
        si = F[t][F[t][:, 2] == 1][:, :2] * PX; si0 = np.c_[si, np.ones(len(si))] @ M; dd, k = gtree.query(si0); k = k[dd < 0.3]
        return img, np.c_[(k % g0.shape[1] + 0.5) * PX, (k // g0.shape[1] + 0.5) * PX]
    lo, hi = np.nanpercentile(film_panel(0)[0], [1, 99.7])
else:
    sm = gaussian_filter(S[:nt].mean(0), 6); med = np.median(sm); bad = np.abs(sm - med) > 4 * 1.4826 * np.median(np.abs(sm - med))
    si_all = np.concatenate([f[f[:, 2] == 1][:, :2] for f in F[:nt]]); best = (-1e9, 0, 0)
    for r0 in range(0, H - ny + 1, 4):
        for c0 in range(0, W - nx + 1, 4):
            n = np.sum((si_all[:, 0] >= r0 + 6) & (si_all[:, 0] < r0 + ny - 6) & (si_all[:, 1] >= c0 + 6) & (si_all[:, 1] < c0 + nx - 6))
            sc = n / nt - 30 * bad[r0:r0 + ny, c0:c0 + nx].mean()
            if sc > best[0]: best = (sc, r0, c0)
    _, r0, c0 = best; lo, hi = np.percentile(S[:nt, r0:r0 + ny, c0:c0 + nx], [1, 99.7])

only = os.environ.get("ONLY"); todo = [int(only)] if only else range(1, nt + 1)
imgs = {t: image(frames[t]) for t in todo}; slo, shi = np.percentile(np.stack(list(imgs.values())), [1, 99.7])
tmp = tempfile.mkdtemp(); n_imp = n_sput = n_jump = n_sifr = 0; trail = []
for t in range(1, nt + 1):
    a0, a1 = frames[t - 1], frames[t]; ev = log["frames"][t - 1]["events"]; mv = si_moves(a0, a1)
    jumps = [(p, d) for p, d in mv if 1.1 < np.linalg.norm(d) <= 2.9]
    n_imp += len(ev); n_sput += len(a0) - len(a1); n_jump += len(jumps); n_sifr += len(mv); trail += jumps
    if t not in imgs: continue
    hit = np.array([(np.array([e["x"], e["y"]]) if "x" in e else a0.positions[e["atom"], :2]) % L for e in ev]).reshape(-1, 2); gone = np.array([e["sputtered"] for e in ev], bool)
    fig, axs = plt.subplots(1, 3, figsize=(12.8, 5.9), dpi=150); fig.subplots_adjust(0.008, 0.115, 0.992, 0.88, 0.025)
    ax = axs[0]
    if FMAP:
        img, si = film_panel(t - 1); ax.imshow(np.clip((np.nan_to_num(img, nan=lo) - lo) / (hi - lo), 0, 1), cmap="gray", interpolation="nearest",
                                               origin="lower", extent=(0, L[0], 0, L[1]))
        ax.scatter(si[:, 0], si[:, 1], s=170, facecolors="none", edgecolors=ORANGE, linewidths=1.4); ax.set_xlim(0, L[0]); ax.set_ylim(0, L[1])
    else:
        ax.imshow(np.clip((S[t - 1][r0:r0 + ny, c0:c0 + nx] - lo) / (hi - lo), 0, 1), cmap="gray", interpolation="nearest")
        si = F[t - 1][F[t - 1][:, 2] == 1][:, :2] - (r0, c0); si = si[(si[:, 0] > 0) & (si[:, 0] < ny) & (si[:, 1] > 0) & (si[:, 1] < nx)]
        ax.scatter(si[:, 1], si[:, 0], s=170, facecolors="none", edgecolors=ORANGE, linewidths=1.4); ax.set_xlim(0, nx); ax.set_ylim(ny, 0)
    ax = axs[1]; ax.imshow(np.clip((imgs[t] - slo) / (shi - slo), 0, 1), cmap="gray", interpolation="nearest", origin="lower",
                           extent=(0, L[0], 0, L[1]))
    p = a1.positions[sym(a1) == "Si", :2] % L; ax.scatter(p[:, 0], p[:, 1], s=170, facecolors="none", edgecolors=ORANGE, linewidths=1.4)
    ax = axs[2]; seg, nb = bonds(a1); s1 = sym(a1); q = a1.positions[:, :2] % L; ax.set_facecolor("#f4f5f7")
    bb = ax.get_window_extent(); pt = min(bb.width / L[0], bb.height / L[1]) * 72 / fig.dpi  # points per A
    ax.add_collection(LineCollection(seg, colors="#16181c", linewidths=0.30 * pt, capstyle="round", zorder=1))    # sticks: dark rim
    ax.add_collection(LineCollection(seg, colors="#b9bec6", linewidths=0.17 * pt, capstyle="round", zorder=1.1))  # and light core
    c = s1 == "C"; order = np.argsort(a1.positions[:, 2])  # lower atoms first
    balls(ax, q[order][(c & (nb >= 3))[order]], 0.36, "#565c66", "#8d949f", 3)
    balls(ax, q[c & (nb < 3)], 0.36, RED, "#ff8787", 4)
    for p0, d in trail: ax.plot([p0[0], p0[0] + d[0]], [p0[1], p0[1] + d[1]], color=ORANGE, lw=1.8, alpha=0.55, zorder=4.6)
    balls(ax, q[~c], 0.58, ORANGE, "#ffd66b", 5)
    for ax in axs[1:]:
        ax.scatter(hit[~gone, 0], hit[~gone, 1], s=90, facecolors="none", edgecolors=BLUE, linewidths=1.5, zorder=6)
        ax.scatter(hit[gone, 0], hit[gone, 1], s=90, marker="x", c=RED, linewidths=2.0, zorder=6)
        for p0, d in jumps:
            ax.annotate("", xy=p0 + 2.2 * d, xytext=p0 - 1.2 * d, zorder=7,
                        arrowprops=dict(arrowstyle="-|>", color=ORANGE, lw=2.0, mutation_scale=13))
        ax.set_xlim(0, L[0]); ax.set_ylim(0, L[1]); ax.set_aspect("equal")
    for ax, ttl in zip(axs, ("experiment (Valleti et al. 2021), " + ("same region" if FMAP else "same scale"), "simulation as a STEM image",
                             "simulation: ball-and-stick model")):
        ax.set_xticks([]); ax.set_yticks([]); ax.set_title(ttl, fontsize=11)
        for sp in ax.spines.values(): sp.set_visible(False)
    fig.suptitle(f"Beam-driven MD of Si in graphene (fine-tuned MACE, 100 kV, seed {log['seed']})   ·   frame {t} / {nt}"
                 f"   ·   {t * 33.5 / 60:4.1f} min of beam", fontsize=12, y=0.975)
    hd = [Line2D([], [], marker="o", ls="", mfc="none", mec=ORANGE, mew=1.4, ms=10, label="Si"),
          Line2D([], [], marker="o", ls="", mfc="none", mec=BLUE, mew=1.5, ms=8, label="C hit by an electron (> 12 eV) in this frame"),
          Line2D([], [], marker="x", ls="", mec=RED, mew=2, ms=8, label="hit C left the sheet"),
          Line2D([], [], color=ORANGE, lw=2, marker=">", ms=6, label="Si jump (> 1.1 Å)"),
          Line2D([], [], marker="o", ls="", mfc=RED, mec="none", ms=5, label="C with fewer than 3 bonds")]
    fig.legend(handles=hd, loc="lower center", ncol=5, frameon=False, fontsize=9.5, bbox_to_anchor=(0.5, 0.045), columnspacing=1.6)
    fig.text(0.5, 0.018, f"so far:  {n_imp} impacts   ·   {n_sput} atoms sputtered   ·   {n_jump} Si jumps "
             f"in {n_sifr} Si-frames ({n_jump / max(n_sifr, 1):.2f} per Si per frame)", ha="center", fontsize=10.5)
    fig.savefig(os.path.join(tmp, f"f{t:03d}.png") if not only else out.replace(".mp4", f"_f{t:03d}.png")); plt.close(fig)
print(dict(seed=log["seed"], frames=nt, impacts=n_imp, sputtered=n_sput, si_jumps=n_jump, si_frames=n_sifr))
if not only:  # 3 frames per second, each frame held; H.264 for any player
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "3", "-start_number", "1", "-i", os.path.join(tmp, "f%03d.png"),
                    "-vf", "scale=1920:-2,fps=30", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "31", "-preset", "slow",
                    "-movflags", "+faststart", out], check=True)
    print("wrote", out)
