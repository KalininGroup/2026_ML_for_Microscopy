"""QTAIM molecular graphs of site R of molecule 4 (H, NH2, OH, SH), for the slides (English).

Usage: python scripts/fig_qtaim_grafos.py
Inputs: sims/paquete3/qtaim_paths/<g>/{CPprop.txt, paths.txt} (Multiwfn: CP search from nuclei, midpoints and
triangles; (3,−3)–(3,−1) paths; paths.txt in bohr, checked) and sims/paquete3/orca/<g>/opt.xyz
(ωB97X-D4/def2-TZVP on r²SCAN-3c geometry). Output: results/figures/qtaim_grafos_sitio_en.png.
Projection: mean plane of the molecule (Kabsch on the v3 "up" geometry); 5.5 Å crop around the site atom
(index from `p14_detectabilidad.site_index`). ρ and ∇²ρ (a.u.) are annotated at the substituent BCPs.
"""
import importlib.util
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots  # noqa: E402
from afmstruct import simulate as sim  # noqa: E402

spec = importlib.util.spec_from_file_location("p14", ROOT / "scripts/p14_detectabilidad.py")
p14 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p14)
BOHR = 0.529177210903
GROUPS = {"H": "R = H", "NH2": "R = NH$_2$", "OH": "R = OH", "SH": "R = SH"}
COL = {"H": "#d9d9d9", "C": "#404040", "N": "#3b6fd1", "O": "#d93b3b", "S": "#e0b000"}
SIZE = {"H": 60, "C": 140, "N": 150, "O": 150, "S": 220}
RADIO = 4.6


def cps(path):
    out = []
    for b in re.split(r"-{5,}\s+CP\s+\d+,\s+Type ", path.read_text(errors="ignore"))[1:]:
        g = lambda k: float(re.search(re.escape(k) + r":\s*(\S+)", b).group(1))  # noqa: E731
        pos = np.array(re.search(r"Position \(Angstrom\):\s+(\S+)\s+(\S+)\s+(\S+)", b).groups(), float)
        out.append((b[:6], pos, g("Density of all electrons"), g("Laplacian of electron density")))
    return out


def paths(path):
    out = []
    for blk in path.read_text().split("Path index:")[1:]:
        L = blk.strip().split("\n")
        n = int(L[1])
        out.append(np.array([[float(v) for v in L[2 + i].split()] for i in range(n)]) * BOHR)
    return out


def main():
    plots.slide_style(10)
    fig, axs = plt.subplots(2, 2, figsize=(7.2, 6.6)); axs = axs.ravel()
    norm = Normalize(0.0, 0.35)
    cmap = plt.get_cmap("viridis")
    for ax, (g, title) in zip(axs, GROUPS.items()):
        s, xd = sim.read_xyz(ROOT / "sims/paquete3/orca" / g / "opt.xyz")
        _, yv = sim.read_xyz(ROOT / "sims/paquete2/variantes_v3" / g / "geometria_arriba.xyz")
        ca, cb = xd.mean(0), yv.mean(0)
        U, _, Vt = np.linalg.svd((xd - ca).T @ (yv - cb))
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        T = lambda p: (p - ca) @ R + cb  # noqa: E731
        y = T(xd)
        i0 = p14.site_index(g)
        heavy = np.array([e != "H" for e in s])
        cen = y[heavy, :2].mean(0)
        u = (cen - y[i0, :2]) / np.linalg.norm(cen - y[i0, :2])
        c0 = y[i0, :2] + 1.1 * u                        # ventana desplazada hacia la molécula: el sitio queda en el borde
        lab = 0
        near = lambda p: np.linalg.norm(p[..., :2] - c0, axis=-1) < RADIO  # noqa: E731
        for P in paths(ROOT / "sims/paquete3/qtaim_paths" / g / "paths.txt"):
            Q = T(P)
            if near(Q).any():
                ax.plot(Q[:, 0], Q[:, 1], color="#8c8c8c", lw=1.4, zorder=1)
        for e, p in zip(s, y):
            if near(p):
                ax.scatter(*p[:2], s=SIZE[e], color=COL[e], edgecolor="black", lw=0.6, zorder=3)
                if e != "C":
                    ax.text(p[0], p[1], e if e != "H" else "", ha="center", va="center", fontsize=8, color="white", zorder=4)
        sub = [i for i in range(len(s)) if np.linalg.norm(y[i] - y[i0]) < 1.9] + [i0]
        for typ, pos, rho, lap in cps(ROOT / "sims/paquete3/qtaim_paths" / g / "CPprop.txt"):
            q = T(pos)
            if not near(q):
                continue
            if typ.startswith("(3,-1)"):
                ax.scatter(*q[:2], marker="s", s=34, color=cmap(norm(rho)), edgecolor="black", lw=0.4, zorder=5)
                d2 = np.sort(np.linalg.norm(y - q, axis=1))[:2]
                ends = np.argsort(np.linalg.norm(y - q, axis=1))[:2]
                if i0 in ends and lab < 2:              # BCP de un enlace del átomo del sitio (C–X y uno X–H)
                    perp = np.array([-u[1], u[0]])
                    off = -75 * u + 38 * perp * (1 if lab == 0 else -1)   # hacia fuera de la molécula, uno a cada lado
                    ax.annotate(f"ρ = {rho:.3f}\n∇²ρ = {lap:+.2f}", q[:2], xytext=off, textcoords="offset points", fontsize=9,
                                ha="center", va="center", bbox=dict(facecolor="white", edgecolor="#999999", pad=2),
                                arrowprops=dict(arrowstyle="-", color="#777777", lw=0.8), zorder=6)
                    lab += 1
            elif typ.startswith("(3,+1)"):
                ax.scatter(*q[:2], marker="^", s=40, color=plots.S_ORANGE, edgecolor="black", lw=0.4, zorder=5)
        ax.set_xlim(c0[0] - RADIO, c0[0] + RADIO); ax.set_ylim(c0[1] - RADIO, c0[1] + RADIO)
        ax.set_aspect("equal"); ax.axis("off"); ax.set_title(title, fontsize=13)
    sm = plt.cm.ScalarMappable(norm=norm, cmap=cmap)
    cb = fig.colorbar(sm, ax=axs, fraction=0.03, pad=0.02); cb.set_label("ρ at bond critical point (a.u.)", fontsize=10)
    fig.text(0.01, -0.03, "■ bond critical point (3,−1)   ▲ ring critical point (3,+1)   — bond paths   ·   ωB97X-D4/def2-TZVP, Multiwfn",
             fontsize=9, color="#555555")
    fig.savefig(ROOT / "results/figures/qtaim_grafos_sitio_en.png", dpi=220, bbox_inches="tight")
    print("escrita qtaim_grafos_sitio_en.png")


if __name__ == "__main__":
    main()
