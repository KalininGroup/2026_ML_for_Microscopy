"""Laplacian of the electron density at the studied site, per group R.

Usage: python -u scripts/p9_figura_laplaciano.py
For H, NH2, OH and SH it draws ∇²ρ (ωB97X-D4/def2-TZVP, Multiwfn cube) on the local plane of the benzene ring that
carries the substituent, in the SAME orientation and scale as the measured crop of molecule 4 (calibration pose, face
from `figura_laplaciano`). It is an explanatory figure: the tip does not measure ∇²ρ, and a sharp line in CO-tip AFM
is not a bond path. It enters no score.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import SymLogNorm
from scipy import ndimage as ndi

sys.path.insert(0, str(Path(__file__).parent))
import p9_isodensidad as q  # noqa: E402
m = q.m
from afmstruct.cube import read_cube  # noqa: E402

F, ROOT = m.cfg["figura_laplaciano"], m.ROOT
VAR = ROOT / m.cfg["variantes"]["salida"]


def affine_sim_to_exp(reg, shape, exp_shape):
    """Afín (px simulación → px experimento) ajustada con marcadores que pasan por las mismas operaciones que la imagen."""
    ny, nx = shape
    src = np.array([[int(nx * fx), int(ny * fy)] for fx in (0.3, 0.5, 0.7) for fy in (0.3, 0.5, 0.7)], float); dst = []
    ident = type("R", (), dict(mirror=reg.mirror, angle_deg=reg.angle_deg, shift_px=reg.shift_px, z0_index=0))()
    for x0, y0 in src:
        mk = np.zeros((2, ny, nx), np.float32); mk[:, int(y0) - 2:int(y0) + 3, int(x0) - 2:int(x0) + 3] = 1
        img = ndi.gaussian_filter(m.apply_pose(mk, np.array([0.0, 1.0]), np.array([0.0]), ident, exp_shape, fill="constant")[0], 2)
        dst.append((*ndi.center_of_mass(img)[::-1], img.sum()) if img.max() > 0.05 else (np.nan, np.nan, 0.0))
    dst = np.array(dst, float); ok = np.isfinite(dst[:, 0]) & (dst[:, 2] > 0.95 * np.nanmax(dst[:, 2]))   # fuera los marcadores cortados por el borde
    dst = dst[:, :2]
    G = np.c_[src[ok] + np.array([0.0, 0.0]), np.ones(ok.sum())]
    A, *_ = np.linalg.lstsq(G, dst[ok], rcond=None)
    return A, int(ok.sum()), float(np.abs(G @ A - dst[ok]).max())


def main():
    face = F["cara"]
    _, reg = m.pose(face)
    step = float(open(VAR / "H" / face / "params.ini").read().split("scanStep")[1].split()[0])
    d = np.load(VAR / "H" / face / f"df_A{m.P['amplitudes_A'][1]:.2f}.npz")
    A, nmk, res = affine_sim_to_exp(reg, d["df"].shape[1:], m.EXP.df_Hz.shape[1:])
    print(f"pose cara {face}: ángulo {reg.angle_deg:.1f}°, espejo {reg.mirror}; afín con {nmk} marcadores, residuo máx. {res:.2f} px ")
    M, t = A[:2].T, A[2]                         # exp_px = M · sim_px + t   (columnas x, y)
    Minv = np.linalg.inv(M)
    mols = {g: q.read_mol(VAR / g / face / "mol.xyz") for g in F["grupos"]}
    sH, xH = mols["H"]; heavyH = xH[[s != "H" for s in sH]]
    site = {}
    for g, (s, x) in mols.items():
        if g == "H":
            continue
        new = [i for i in range(len(s)) if s[i] != "H" and np.linalg.norm(heavyH - x[i], axis=1).min() > 0.7]
        if len(new) != 1:
            raise SystemExit(f"{g}: {len(new)} átomos pesados nuevos frente a R = H; esperaba 1")
        site[g] = new[0]
    xs_mean = np.mean([mols[g][1][i] for g, i in site.items()], axis=0)
    hs = [i for i in range(len(sH)) if sH[i] == "H"]
    site["H"] = hs[int(np.argmin(np.linalg.norm(xH[hs] - xs_mean, axis=1)))]
    print("átomo del sitio por grupo:", {g: f"{mols[g][0][i]}{i} en {np.round(mols[g][1][i], 2)}" for g, i in site.items()})
    k = int(np.argmin(np.abs(m.EXP.z_A - F["z_corte_A"])))
    hw = F["semiancho_A"]; n = int(round(hw / m.EXP.dx_A))
    fig, axs = plt.subplots(1, 1 + len(F["grupos"]), figsize=(3.3 * (1 + len(F["grupos"])), 3.9))
    norm = SymLogNorm(F["linthresh_ua"], vmin=-F["vmax_ua"], vmax=F["vmax_ua"])
    center_exp = None
    for ax, g in zip(axs[1:], F["grupos"]):
        s, x = mols[g]; i0 = site[g]
        cs = [i for i in range(len(s)) if s[i] == "C"]
        c1 = cs[int(np.argmin(np.linalg.norm(x[cs] - x[i0], axis=1)))]
        ring = [i for i in cs if np.linalg.norm(x[i] - x[c1]) < F["radio_anillo_A"]]
        G = np.c_[x[ring, :2], np.ones(len(ring))]; pl, *_ = np.linalg.lstsq(G, x[ring, 2], rcond=None)   # z = a x + b y + c
        tilt = np.degrees(np.arctan(np.hypot(pl[0], pl[1])))
        cen = np.r_[x[c1, :2] / step, 1.0] @ A                       # carbono del sitio en px experimentales (x, y)
        if center_exp is None:
            center_exp = cen                                          # todas las viñetas comparten el centro de R = H
        fine = 4                                                      # submuestreo del píxel experimental
        off = (np.arange(-n * fine, n * fine + 1) / fine)
        EX, EY = np.meshgrid(center_exp[0] + off, center_exp[1] + off)
        simpx = (np.stack([EX, EY], -1) - t) @ Minv.T
        X, Y = simpx[..., 0] * step, simpx[..., 1] * step
        pts = np.stack([X, Y, pl[0] * X + pl[1] * Y + pl[2]], -1)
        cube = read_cube(ROOT / f"sims/paquete3/orca/{g}/laplacian.cub")
        if [q.SYM[z] for z in cube.numbers] != s:
            raise SystemExit(f"{g}: orden de átomos distinto entre el cubo y mol.xyz")
        R, cP, cQ, rmsd = q.kabsch(cube.positions_A, x)
        idx = ((pts - cQ) @ R + cP - cube.origin_A) / np.diag(cube.step_A)
        L = ndi.map_coordinates(cube.data, idx.reshape(-1, 3).T, order=1, mode="constant", cval=0.0).reshape(X.shape)
        print(f"{g}: rmsd DFT–ppafm {rmsd:.3f} Å; plano con {len(ring)} carbonos, inclinación {tilt:.1f}°; átomo del sitio a {x[i0, 2] - (pl[0] * x[i0, 0] + pl[1] * x[i0, 1] + pl[2]):+.2f} Å del plano")
        ext = [-hw, hw, hw, -hw]
        im = ax.imshow(L, cmap="RdBu", norm=norm, extent=ext)
        ax.contour(off * m.EXP.dx_A, off * m.EXP.dx_A, L, levels=[0], colors="k", linewidths=0.5)
        exp_at = (np.c_[x[:, :2] / step, np.ones(len(x))] @ A - center_exp) * m.EXP.dx_A
        dz = x[:, 2] - (pl[0] * x[:, 0] + pl[1] * x[:, 1] + pl[2])
        for i, el in enumerate(s):
            if abs(exp_at[i, 0]) < hw - 0.2 and abs(exp_at[i, 1]) < hw - 0.2 and abs(dz[i]) < 0.6:
                ax.text(exp_at[i, 0], exp_at[i, 1], el, fontsize=7 if el != "H" else 5.5, ha="center", va="center",
                        color="k", fontweight="bold" if i == i0 else "normal")
        ax.set_title(f"R = {g}: ∇²ρ en el plano del anillo", fontsize=9); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    cb = fig.colorbar(im, ax=axs[1:], fraction=0.015, pad=0.01); cb.set_label("∇²ρ (u.a.)  ·  rojo: concentración de carga (< 0)", fontsize=7)
    r0, c0 = int(round(center_exp[1])), int(round(center_exp[0]))
    crop = m.EXP.df_Hz[k][max(0, r0 - n):r0 + n + 1, max(0, c0 - n):c0 + n + 1]
    print(f"centro del sitio en la pila (fila, col) = ({r0}, {c0}); recorte {crop.shape}; ventana de la pila {m.EXP.df_Hz.shape[1:]}")
    axs[0].imshow(crop, cmap="gray", extent=[-(c0 - max(0, c0 - n)) * m.EXP.dx_A, (crop.shape[1] - 1 - (c0 - max(0, c0 - n))) * m.EXP.dx_A,
                                             (crop.shape[0] - 1 - (r0 - max(0, r0 - n))) * m.EXP.dx_A, -(r0 - max(0, r0 - n)) * m.EXP.dx_A])
    axs[0].set_xlim(-hw, hw); axs[0].set_ylim(hw, -hw)
    axs[0].set_title(f"Δf medido (M4), Z = {m.EXP.z_A[k]:.1f} Å", fontsize=9); axs[0].set_xticks([]); axs[0].set_yticks([]); axs[0].grid(False)
    axs[0].plot([-hw + 0.4, -hw + 2.4], [hw - 0.4, hw - 0.4], color="w", lw=2); axs[0].text(-hw + 1.4, hw - 0.6, "2 Å", color="w", fontsize=7, ha="center", va="bottom")
    fig.supxlabel("Advertencia: la punta no mide ∇²ρ, y una línea nítida en AFM con punta CO no es un camino de enlace. Figura explicativa; no interviene en ninguna puntuación.\n"
                  "Las cinco viñetas comparten centro (carbono del sitio), orientación y escala. La colocación depende de la pose del registro y de la deriva (no acotada).",
                  fontsize=7, color="#d9534f")
    fig.suptitle("scripts/p9_figura_laplaciano.py · configs/simulacion.yaml (figura_laplaciano) · ωB97X-D4/def2-TZVP · malla del cubo 0,18 Å", fontsize=7, color=m.plots.MUTED)
    fig.savefig(ROOT / F["salida"], dpi=110)
    print("FIN")


if __name__ == "__main__":
    main()
