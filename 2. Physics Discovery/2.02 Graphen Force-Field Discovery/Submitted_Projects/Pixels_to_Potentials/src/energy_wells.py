"""3D picture of the force law: the energy well felt by a C atom in graphene and by
a substitutional Si atom, when the atom is moved sideways with its three
neighbours held fixed.

C:  three C-C bonds, k = 45 eV/A^2 (MACE; literature 43.8), length 1.42 A, flat.
Si: three Si-C bonds, k = 32 eV/A^2, r_eq = 1.80 A (this work), Si 0.85 A above
    its neighbours (MACE), so the in-plane projection of each bond is 1.56 A.

Writes figures/fig12_energy_wells.png and videos/energy_wells.mp4 (one full turn in 12 s, loops seamlessly).
Usage: python src/energy_wells.py <out_dir>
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
from matplotlib.colors import LightSource

K_CC, R_CC = 45.0, 1.42
K_SIC, R_SIC, H_SI = 32.0, 1.80, 0.85
EMAX = 6.0                      # eV, top of the z axis
L = 0.42                        # A, largest sideways displacement shown


def well(k, r0, h, proj):
    ang = np.deg2rad([90, 210, 330])
    nb = proj * np.c_[np.cos(ang), np.sin(ang)]
    rr, th = np.meshgrid(np.linspace(0, L, 60), np.linspace(0, 2 * np.pi, 121))
    X, Y = rr * np.cos(th), rr * np.sin(th)          # circular domain: a bowl, not a clipped box
    U = np.zeros_like(X)
    for xn, yn in nb:
        r = np.sqrt((X - xn) ** 2 + (Y - yn) ** 2 + h ** 2)
        U += 0.5 * k * (r - r0) ** 2
    return X, Y, U - U.min()


def curvature(k, r0, h, proj, d=1e-3):
    X = np.array([[-d, 0.0, d]]); ang = np.deg2rad([90, 210, 330])
    U = sum(0.5 * k * (np.sqrt((X - proj * np.cos(a)) ** 2 + (proj * np.sin(a)) ** 2 + h ** 2) - r0) ** 2 for a in ang)
    return float((U[0, 2] - 2 * U[0, 1] + U[0, 0]) / d ** 2)


def draw(ax, X, Y, U, cmap, title, az):
    Uc = U
    ls = LightSource(azdeg=315, altdeg=45)
    rgb = ls.shade(Uc, cmap=plt.get_cmap(cmap), vert_exag=0.3, blend_mode="soft", vmin=0, vmax=EMAX)
    ax.plot_surface(X, Y, Uc, facecolors=rgb, rstride=1, cstride=1, linewidth=0, antialiased=False, shade=False)
    ax.set_zlim(0, EMAX); ax.set_xlim(-L, L); ax.set_ylim(-L, L)
    ax.set_xlabel("x (Å)"); ax.set_ylabel("y (Å)"); ax.set_zlabel("energy (eV)")
    ax.view_init(elev=28, azim=az); ax.set_title(title, fontsize=11)


def frame(path, wells, az):
    fig = plt.figure(figsize=(12, 5.6), dpi=130)
    for n, (X, Y, U, cmap, title) in enumerate(wells):
        ax = fig.add_subplot(1, 2, n + 1, projection="3d")
        draw(ax, X, Y, U, cmap, title, az)
    fig.suptitle("Our force law as a landscape: push the atom sideways, how fast does the energy rise?", fontsize=12, y=0.98)
    fig.subplots_adjust(left=0, right=1, bottom=0.02, top=0.84, wspace=0.02)
    fig.savefig(path); plt.close(fig)


def main(out_dir):
    Xc, Yc, Uc = well(K_CC, R_CC, 0.0, R_CC)
    proj = np.sqrt(R_SIC ** 2 - H_SI ** 2)
    Xs, Ys, Us = well(K_SIC, R_SIC, H_SI, proj)
    kc, ks = curvature(K_CC, R_CC, 0.0, R_CC), curvature(K_SIC, R_SIC, H_SI, proj)
    def e_at(k, r0, h, p, x=0.1):
        ang = np.deg2rad(np.linspace(0, 360, 73)); out = []
        for t in ang:
            px, py = x * np.cos(t), x * np.sin(t)
            out.append(sum(0.5 * k * (np.sqrt((px - p * np.cos(a)) ** 2 + (py - p * np.sin(a)) ** 2 + h ** 2) - r0) ** 2
                           for a in np.deg2rad([90, 210, 330])))
        base = 3 * 0.5 * k * (np.sqrt(p ** 2 + h ** 2) - r0) ** 2
        return float(np.mean(out) - base)
    e01c, e01s = e_at(K_CC, R_CC, 0.0, R_CC), e_at(K_SIC, R_SIC, H_SI, proj)
    wells = [(Xc, Yc, Uc, "viridis", f"C in graphene: steep, narrow well\nsideways stiffness {kc:.0f} eV/Å²"),
             (Xs, Ys, Us, "plasma", f"Si in graphene: about half as steep\nsideways stiffness {ks:.0f} eV/Å²")]
    frame(out_dir / "figures" / "fig12_energy_wells.png", wells, -60)
    with tempfile.TemporaryDirectory() as td:
        td = Path(td)
        for n, az in enumerate(np.linspace(-60, 300, 288, endpoint=False)):
            frame(td / f"f{n:04d}.png", wells, az)
        (out_dir / "videos").mkdir(exist_ok=True)
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-framerate", "24", "-i", str(td / "f%04d.png"),
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        str(out_dir / "videos" / "energy_wells.mp4")], check=True)
    res = dict(sideways_stiffness_C_eV_A2=kc, sideways_stiffness_Si_eV_A2=ks, ratio_Si_over_C=ks / kc,
               energy_at_0p1A_C_eV=e01c, energy_at_0p1A_Si_eV=e01s,
               inputs=dict(k_CC=K_CC, r_CC=R_CC, k_SiC=K_SIC, r_eq_SiC=R_SIC, si_height=H_SI))
    (out_dir / "results" / "energy_wells.json").write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
