"""3D loss landscape of the differentiable image fit (src/image_fit.py).

Evaluates the Poisson negative log-likelihood of the real movie on a grid of the
projected Si-C length L1 and the shell-2 push (every other parameter at the
fitted optimum), draws it as a 3D surface, and overlays the path gradient
descent took from the unpushed start. Writes figures/fig15_loss_landscape.png
and videos/loss_landscape.mp4 (camera turns while a ball rolls down the path).

Usage: python src/loss_landscape.py <data_dir> <out_dir>
"""
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.colors import LightSource

sys.path.insert(0, str(Path(__file__).parent))
import image_fit as F  # noqa: E402

ORANGE = "#E07B39"


def grid_loss(m, X, ctr, phi, occ, L1s, p2s):
    X, ctr, phi, occ = (torch.as_tensor(a) for a in (X, ctr, phi, occ.astype(float)))
    L0, P0 = m.L1.detach().clone(), m.push.detach().clone()
    Z = np.zeros((len(p2s), len(L1s)))
    with torch.no_grad():
        for i, p2 in enumerate(p2s):
            for j, L1 in enumerate(L1s):
                m.L1.data = torch.tensor(L1); push = P0.clone(); push[0] = p2; m.push.data = push
                Z[i, j] = float(F.nll(m, X, ctr, phi, occ))
    m.L1.data = L0; m.push.data = P0
    return Z


def draw(ax, Lg, Pg, Z, path, k, az, zmax):
    Zc = Z
    ls = LightSource(azdeg=315, altdeg=40)
    rgb = ls.shade(Zc, cmap=plt.get_cmap("viridis"), vert_exag=0.5, blend_mode="soft", vmin=0, vmax=zmax)
    ax.computed_zorder = False          # draw in call order so the path stays on top of the surface
    ax.plot_surface(Lg, Pg, Zc, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False,
                    alpha=0.92, zorder=1)
    ax.plot(path[:k + 1, 0], path[:k + 1, 1], path[:k + 1, 2] + zmax * 0.01, color="white", lw=2.2, zorder=5)
    ax.scatter([path[k, 0]], [path[k, 1]], [path[k, 2] + zmax * 0.02], color=ORANGE, s=110, depthshade=False,
               edgecolors="white", zorder=6)
    ax.set_xlabel("projected Si–C length (Å)"); ax.set_ylabel("2nd-ring push (Å)"); ax.set_zlabel("misfit (√ scale)")
    ax.set_zlim(0, zmax); ax.view_init(elev=32, azim=az); ax.set_zticks([])


def main(data_dir, out_dir):
    X, ctr, phi, occ, frame = F.real_patches(data_dir)
    m = F.ImageModel(len(X)); m.load_state_dict(torch.load(out_dir / "results" / "image_fit_model.pt"))
    res = json.loads((out_dir / "results" / "image_fit.json").read_text())
    L1s = np.linspace(1.38, 1.76, 29); p2s = np.linspace(-0.05, 0.40, 25)
    cache = out_dir / "results" / "loss_landscape.npz"
    if cache.exists():
        Z = np.load(cache)["Z"]
    else:
        Z = grid_loss(m, X, ctr, phi, occ, L1s, p2s); Z -= Z.min()
    Lg, Pg = np.meshgrid(L1s, p2s)
    raw = np.load(out_dir / "results" / "image_fit_path.npy")         # it, loss, L1, push2..5
    # path heights on the same surface (interpolated), so the ball sits on it
    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((p2s, L1s), Z, bounds_error=False, fill_value=None)
    pl = np.clip(raw[:, 2], L1s[0], L1s[-1]); pp = np.clip(raw[:, 3], p2s[0], p2s[-1])
    path = np.c_[pl, pp, interp(np.c_[pp, pl])]
    np.savez(cache, L1s=L1s, p2s=p2s, Z=Z, path=path)              # raw misfit (NLL minus its minimum)
    # show sqrt(misfit): keeps the valley and the steep walls on one scale without clipping
    Z = np.sqrt(np.maximum(Z, 0)); path[:, 2] = np.sqrt(np.maximum(path[:, 2], 0)); zmax = Z.max() * 1.02

    fig = plt.figure(figsize=(8, 6.4), dpi=150); ax = fig.add_subplot(projection="3d")
    draw(ax, Lg, Pg, Z, path, len(path) - 1, -55, zmax)
    ax.set_title(f"Learning the Si–C bond from the images: the misfit landscape\n"
                 f"gradient descent rolls from the unpushed 1.42 Å into the valley at {res['L1_A']:.3f} Å", fontsize=10)
    fig.subplots_adjust(left=0, right=1, bottom=0, top=0.92)
    fig.savefig(out_dir / "figures" / "fig15_loss_landscape.png"); plt.close(fig)

    with tempfile.TemporaryDirectory() as td:
        td = Path(td); n = 120
        ks = np.unique(np.round(np.geomspace(1, len(path), 90)).astype(int) - 1)
        ks = np.r_[ks, [ks[-1]] * (n - len(ks))]
        for f_i, (k, az) in enumerate(zip(ks, np.linspace(-80, 40, n))):
            fig = plt.figure(figsize=(8, 6.4), dpi=110); ax = fig.add_subplot(projection="3d")
            draw(ax, Lg, Pg, Z, path, k, az, zmax)
            ax.set_title(f"gradient-descent step {int(raw[k, 0]) + 1}: projected Si–C = {path[k, 0]:.3f} Å", fontsize=11)
            fig.subplots_adjust(left=0, right=1, bottom=0, top=0.93)
            fig.savefig(td / f"f{f_i:04d}.png"); plt.close(fig)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "20", "-i", str(td / "f%04d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(out_dir / "videos" / "loss_landscape.mp4")], check=True)
    print("done")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
