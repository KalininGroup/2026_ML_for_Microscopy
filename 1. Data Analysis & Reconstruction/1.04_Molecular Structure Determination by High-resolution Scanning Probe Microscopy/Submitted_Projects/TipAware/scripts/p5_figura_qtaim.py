"""Figure: QTAIM graph of molecule 4 (R = H, ωB97X-D4/def2-TZVP) overlaid on the measured image.

Usage: python -u scripts/p5_figura_qtaim.py
The molecule is placed with the global registration pose (local metric, free rotation) of variant R = H, for the
face and amplitude given in `configs/simulacion.yaml → figura_qtaim`. Atomic positions and critical points are carried
from the simulated to the experimental frame with an affine transform fitted to markers that go through the same
operations as the image. Caveat that must go with the figure: a sharp line in CO-tip AFM is not a bond path; this
only shows where each falls.
"""
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import yaml

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import plots, simulate as sim  # noqa: E402
from afmstruct.graph import molecule_mask_stack  # noqa: E402
from afmstruct.preprocess import Stack  # noqa: E402
from afmstruct.score import apply_pose, log_stack, register  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
F, V, P, B, ML = cfg["figura_qtaim"], cfg["variantes"], cfg["ppafm"], cfg["busqueda"], cfg["metrica_local"]
COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}
PX = P["paso_xy_A"]
EXP = Stack.load(ROOT / "data/processed/pilas", "M4")
SIG = ML["log_sigma_A"] / EXP.dx_A
plots.style()


def cps(path):
    out = []
    for b in re.split(r"-{5,}\s+CP\s+\d+,\s+Type ", path.read_text(errors="ignore"))[1:]:
        pos = np.array(re.search(r"Position \(Angstrom\):\s+(\S+)\s+(\S+)\s+(\S+)", b).groups(), float)
        out.append((b[:6], pos, float(re.search(r"Density of all electrons:\s*(\S+)", b).group(1))))
    return out


def main():
    face, amp = F["cara"], F["amplitud_A"]
    d = np.load(ROOT / V["salida"] / "H" / face / f"df_A{amp:.2f}.npz")
    df, z, lo = d["df"], d["z"], d["lo"]
    mask = molecule_mask_stack(EXP.df_Hz); elog = log_stack(EXP.df_Hz, SIG); slog = log_stack(df, SIG)
    r = register(elog, EXP.z_A, slog, z, range(0, 360, B["paso_angulo_grueso"]), mask=mask, z0_step=B["paso_z0_grueso"])
    fine = np.arange(r.angle_deg - B["ventana_angulo_fina"], r.angle_deg + B["ventana_angulo_fina"] + 0.1, B["paso_angulo_fino"])
    r2 = register(elog, EXP.z_A, slog, z, fine, mirrors=(r.mirror,), mask=mask, z0_step=1)
    r = r2 if r2.score >= r.score else r
    print(f"pose: cara {face}, A {amp}, ángulo {r.angle_deg}, espejo {r.mirror}, ZNCC local {r.score:.3f}", flush=True)
    # Transformación afín marco simulado (px) -> marco experimental (px), ajustada con marcadores
    ny, nx = df.shape[1:]
    src = np.array([[nx * fx, ny * fy] for fx in (0.3, 0.5, 0.7) for fy in (0.3, 0.5, 0.7)])
    dst = []
    for x0, y0 in src:
        m = np.zeros((2, ny, nx), np.float32); m[:, int(y0) - 2:int(y0) + 3, int(x0) - 2:int(x0) + 3] = 1
        from scipy import ndimage as ndi
        img = ndi.gaussian_filter(apply_pose(m, z[:2], EXP.z_A[:1], type("R", (), dict(mirror=r.mirror, angle_deg=r.angle_deg, shift_px=r.shift_px, z0_index=0))(), EXP.df_Hz.shape[1:], fill="constant")[0], 2)
        dst.append(np.unravel_index(np.argmax(img), img.shape)[::-1] if img.max() > 0 else (np.nan, np.nan))
    dst = np.array(dst, float); ok = np.isfinite(dst[:, 0])
    A, *_ = np.linalg.lstsq(np.c_[src[ok], np.ones(ok.sum())], dst[ok], rcond=None)
    resid = np.abs(np.c_[src[ok], np.ones(ok.sum())] @ A - dst[ok]).max()
    print(f"transformación afín: {ok.sum()} marcadores, residuo máximo {resid:.2f} px", flush=True)
    to_exp = lambda xy_A: np.c_[(xy_A - lo) / PX, np.ones(len(xy_A))] @ A  # noqa: E731
    # Geometría DFT y puntos críticos, llevados al marco de la simulación (Kabsch sobre la geometría alineada de xTB)
    wd = ROOT / "sims/paquete3/orca/H"
    s, x = sim.read_xyz(wd / "opt.xyz")
    _, ref = sim.read_xyz(ROOT / V["salida"] / "H" / f"geometria_{face}.xyz")
    pc, qc = x.mean(0), ref.mean(0)
    U, _, Vt = np.linalg.svd((x - pc).T @ (ref - qc)); R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    tr = lambda p: (p - pc) @ R + qc  # noqa: E731
    xa = tr(x); print(f"rmsd DFT frente a xTB tras alinear: {np.sqrt(((xa - ref) ** 2).sum(1).mean()):.3f} Å", flush=True)
    dmat = np.linalg.norm(x[:, None] - x[None], axis=2)
    bonds = [(i, j) for i in range(len(s)) for j in range(i + 1, len(s)) if dmat[i, j] < 1.25 * (COV[s[i]] + COV[s[j]])]
    mids = np.array([(x[i] + x[j]) / 2 for i, j in bonds])
    cp = cps(wd / "CPprop.txt")
    extra = [(p, rho) for t, p, rho in cp if t == "(3,-1)" and np.linalg.norm(mids - p, axis=1).min() > 0.45]
    rings = [p for t, p, _ in cp if t == "(3,+1)"]
    P2 = to_exp(xa[:, :2])
    k = int(np.argmin(np.abs(EXP.z_A - F["z_corte_A"])))
    fig, axs = plt.subplots(1, 3, figsize=(15, 4.0))
    imgs = [(EXP.df_Hz[k], f"Δf medido, Z = {EXP.z_A[k]:.1f} Å"), (elog[k], "Δf filtrado (−LoG): realza crestas"),
            (elog[k], "con el grafo QTAIM de la estructura del artículo (R = H)")]
    for ax, (img, title) in zip(axs, imgs):
        ax.imshow(img, cmap="gray", vmin=np.percentile(img, 1), vmax=np.percentile(img, 99.5)); ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
        ax.set_title(title, fontsize=9)
        for sp in ax.spines.values():
            sp.set_visible(False)
    plots.scalebar(axs[0], EXP.dx_A)
    ax = axs[2]
    for i, j in bonds:
        if s[i] != "H" and s[j] != "H":
            ax.plot(P2[[i, j], 0], P2[[i, j], 1], color=plots.ACCENT, lw=1.3, alpha=0.9)
        else:
            ax.plot(P2[[i, j], 0], P2[[i, j], 1], color=plots.ACCENT, lw=0.6, alpha=0.6)
    for i, el in enumerate(s):
        if el not in ("C", "H"):
            ax.text(P2[i, 0], P2[i, 1], el, color="#d9534f", fontsize=8, ha="center", va="center", fontweight="bold")
    rp = to_exp(tr(np.array(rings))[:, :2]); ax.plot(rp[:, 0], rp[:, 1], ".", color="#f0ad4e", ms=4, label="punto crítico de anillo (11)")
    for p, rho in extra:
        i, j = np.argsort(np.linalg.norm(x - p, axis=1))[:2]
        ax.plot(P2[[i, j], 0], P2[[i, j], 1], "--", color="#d9534f", lw=1.6)
        q = to_exp(tr(p[None])[:, :2])[0]
        ax.plot(q[0], q[1], "o", mfc="none", mec="#d9534f", ms=9, mew=1.6)
        ax.annotate(f"{s[i]}···{s[j]}\n{dmat[i, j]:.2f} Å", q, textcoords="offset points", xytext=(10, -4), fontsize=7, color="#d9534f")
    ax.plot([], [], "--o", color="#d9534f", mfc="none", label="camino de enlace no covalente (3)"); ax.legend(loc="lower left", fontsize=6.5, frameon=True, facecolor="white", framealpha=0.85)
    ax.set_xlim(axs[0].get_xlim()); ax.set_ylim(axs[0].get_ylim())
    fig.suptitle(f"M4 · pose: cara «{face}», A = {amp} Å, ZNCC local {r.score:.3f} · la colocación NO está validada (el ajuste no distingue esta estructura de sus señuelos más próximos) · "
                 "scripts/p5_figura_qtaim.py", fontsize=7.5, color=plots.MUTED)
    out = ROOT / F["salida"]; fig.savefig(out, dpi=110); print(out)


if __name__ == "__main__":
    main()
