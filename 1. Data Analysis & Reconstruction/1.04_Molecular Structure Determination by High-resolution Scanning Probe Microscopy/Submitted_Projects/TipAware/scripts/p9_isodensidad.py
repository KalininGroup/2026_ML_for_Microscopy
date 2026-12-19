"""Measured relative heights against two independent predictions.

Usage: python -u scripts/p9_isodensidad.py
Measurement: height of the Δf(z) minimum in each point spectrum over molecule 4 (`p7_vpdata_M4.csv`, scan 748), with
half the approach–retract difference as the uncertainty.
Prediction 1 (density): height of the surface ρ = constant (ωB97X-D4/def2-TZVP, Multiwfn cube) seen from the tip, at
the same point. The DFT geometry is superposed on the ppafm one with a rigid rotation (Kabsch) and from there taken to
the experimental grid with the SAME pose the calibration uses (`p8_calibracion_curvas.pose`).
Prediction 2 (ppafm): height of the minimum of the simulated Δf(z) at the same point, with the lowest-residual tip and
amplitude of the calibration for each face.
Only RELATIVE heights are compared (each series has its mean removed): neither the density surface nor the ppafm z
axis shares an origin with the piezo.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).parent))
import p8_calibracion_curvas as m  # noqa: E402
from afmstruct.cube import read_cube  # noqa: E402

I, C, ROOT = m.cfg["isodensidad"], m.C, m.ROOT
SYM = {1: "H", 6: "C", 7: "N", 8: "O", 16: "S"}


def read_mol(path):
    rows = [l.split() for l in open(path).read().splitlines()[2:] if l.strip()]
    return [r[0] for r in rows], np.array([[float(v) for v in r[1:4]] for r in rows])


def kabsch(P, Q):
    """Giro propio R y centroides tales que Q ≈ (P − cP) R^T + cQ. Devuelve también el rmsd."""
    cP, cQ = P.mean(0), Q.mean(0)
    U, _, Vt = np.linalg.svd((P - cP).T @ (Q - cQ))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    fit = (P - cP) @ R.T + cQ
    return R, cP, cQ, float(np.sqrt(np.mean(np.sum((fit - Q) ** 2, axis=1))))


def height_maps(cube, R, cP, cQ, shape, step, ztop, zbot):
    """Altura (marco de ppafm, Å) del primer cruce ρ = iso bajando desde la punta, en cada píxel de la simulación."""
    ny, nx = shape
    zs = np.arange(ztop, zbot, -I["paso_z_A"])
    logrho = np.log(np.clip(cube.data, 1e-12, None))
    out = {v: np.full((ny, nx), np.nan) for v in I["isovalores_ua"]}
    xs = np.arange(nx) * step
    inv_step = 1.0 / np.diag(cube.step_A)
    for iy in range(ny):
        X, Z = np.meshgrid(xs, zs)                                   # (nz, nx)
        pts = np.stack([X, np.full_like(X, iy * step), Z], axis=-1)  # marco de ppafm
        orca = (pts - cQ) @ R + cP                                   # inversa del giro: fila · R = R^T · columna
        idx = (orca - cube.origin_A) * inv_step
        lr = ndi.map_coordinates(logrho, idx.reshape(-1, 3).T, order=1, mode="constant", cval=np.log(1e-12)).reshape(X.shape)
        for v in I["isovalores_ua"]:
            above = lr >= np.log(v)
            hit = above.any(0); k = above.argmax(0)                  # primer índice (desde arriba) con ρ ≥ iso
            ok = hit & (k > 0)
            cols = np.nonzero(ok)[0]
            a, b = lr[k[cols] - 1, cols], lr[k[cols], cols]
            out[v][iy, cols] = zs[k[cols] - 1] + (np.log(v) - a) / (b - a) * (zs[k[cols]] - zs[k[cols] - 1])
    return out


def to_stack_frame(img, reg):
    """Lleva un mapa (ny, nx) de la malla de ppafm a la ventana experimental con la pose de P1b."""
    ident = type("R", (), dict(mirror=reg.mirror, angle_deg=reg.angle_deg, shift_px=reg.shift_px, z0_index=0))()
    st = np.stack([img, img])
    return m.apply_pose(st, np.array([0.0, 1.0]), np.array([0.0]), ident, m.EXP.df_Hz.shape[1:], fill="constant")[0]


def sample(img, valid, pos, h=0):
    """Media 3×3 en cada punto (como en P1b); con h > 0, desviación típica de esa media al mover el punto ±h px."""
    vals, sd, okk = [], [], []
    for r0, c0 in pos:
        r_, c_ = int(round(r0)), int(round(c0))
        vals.append(img[r_ - 1:r_ + 2, c_ - 1:c_ + 2].mean()); okk.append(valid[r_ - 1:r_ + 2, c_ - 1:c_ + 2].min() > 0.99)
        if h:
            w = [img[r_ + dr - 1:r_ + dr + 2, c_ + dc - 1:c_ + dc + 2].mean() for dr in range(-h, h + 1) for dc in range(-h, h + 1)
                 if valid[r_ + dr - 1:r_ + dr + 2, c_ + dc - 1:c_ + dc + 2].min() > 0.99]
            sd.append(np.std(w) if len(w) > 1 else np.nan)
    return np.array(vals), np.array(sd), np.array(okk)


def zmin_parab(z, s):
    """Altura del pozo: primer mínimo local al acercarse desde lejos (z decreciente), afinado con una parábola.

    No se usa el mínimo global: a alturas muy bajas la curva simulada puede tener un segundo mínimo más hondo, o el
    mínimo puede quedar en el borde de la malla. Devuelve NaN si no hay mínimo interior.
    """
    for i in range(len(s) - 2, 0, -1):
        if s[i] < s[i + 1] and s[i] <= s[i - 1]:
            a, b, c = s[i - 1], s[i], s[i + 1]
            return float(z[i] + 0.5 * (a - c) / (a - 2 * b + c) * (z[1] - z[0]))
    return np.nan


def stats(a, b):
    """r de Pearson con intervalo del 95 % (Fisher), ρ de Spearman, rms de la diferencia de alturas relativas y el
    intervalo de r al quitar un punto cada vez (dependencia de un solo punto)."""
    ok = np.isfinite(a) & np.isfinite(b); a, b = a[ok] - a[ok].mean(), b[ok] - b[ok].mean(); n = int(ok.sum())
    nan = dict(n=n, r=np.nan, r_ic95_inf=np.nan, r_ic95_sup=np.nan, spearman=np.nan, rms_dif_A=np.nan, r_quitando_uno_min=np.nan, r_quitando_uno_max=np.nan)
    if n < 5:
        return nan
    r = float(np.corrcoef(a, b)[0, 1]); zf, se = np.arctanh(np.clip(r, -0.999999, 0.999999)), 1 / np.sqrt(n - 3)
    loo = [np.corrcoef(np.delete(a, i), np.delete(b, i))[0, 1] for i in range(n)]
    return dict(n=n, r=r, r_ic95_inf=float(np.tanh(zf - 1.96 * se)), r_ic95_sup=float(np.tanh(zf + 1.96 * se)),
                spearman=float(spearmanr(a, b)[0]), rms_dif_A=float(np.sqrt(np.mean((a - b) ** 2))),
                r_quitando_uno_min=float(np.min(loo)), r_quitando_uno_max=float(np.max(loo)))


def main():
    mol, E, pos, hyst, z_close, shift = m.experimental()
    t7 = pd.read_csv(ROOT / "results/tables/p7_vpdata_M4.csv"); t7 = t7[t7.scan == 748].set_index("vp")
    z_med, u_med = t7.loc[mol, "z_min_A"].to_numpy(), t7.loc[mol, "z_min_semidif_A"].to_numpy()
    cal = pd.read_csv(ROOT / C["tabla"])
    cube = read_cube(ROOT / I["cubo"].format(variante=I["variante"]))
    ne = int(cube.numbers.sum())
    print(f"cubo: {cube.data.shape}, integral {cube.integral():.2f} e frente a {ne} ({100 * (cube.integral() / ne - 1):+.2f} %)")
    print(f"{len(mol)} puntos {mol}; altura medida del mínimo: {np.round(z_med - z_med.mean(), 2)} Å (± {np.round(u_med, 2)})")
    rows, summ = [], []
    for face in m.cfg["registro"]["caras"]:
        _, reg = m.pose(face)
        sym, Q = read_mol(m.BASE / face / "mol.xyz")
        if [SYM[z] for z in cube.numbers] != sym:
            raise SystemExit("el orden de átomos del cubo y de mol.xyz no coincide")
        R, cP, cQ, rmsd = kabsch(cube.positions_A, Q)
        print(f"cara {face}: rmsd DFT–ppafm tras el giro rígido = {rmsd:.3f} Å; pose ángulo {reg.angle_deg:.1f}°, espejo {reg.mirror}, ZNCC {reg.score:.3f}")
        if rmsd > I["rmsd_max_alineamiento_A"]:
            raise SystemExit("la geometría DFT no encaja con la de ppafm (¿otro enantiómero o confórmero?)")
        b = cal[cal.cara == face].sort_values("rms_Hz").iloc[0]
        d = np.load(m.BASE / face / "fino" / f"df_k{b.klat_N_m}_q{b.carga_e}_A{b.amplitud_A:.2f}.npz")
        step = float(open(m.BASE / face / "params.ini").read().split("scanStep")[1].split()[0])
        if abs(step - m.EXP.dx_A) > 1e-3:
            raise SystemExit(f"paso de la simulación {step} ≠ paso experimental {m.EXP.dx_A}")
        hm = height_maps(cube, R, cP, cQ, d["df"].shape[1:], step, Q[:, 2].max() + I["margen_sobre_atomos_A"], Q[:, 2].min())
        ident = type("R", (), dict(mirror=reg.mirror, angle_deg=reg.angle_deg, shift_px=reg.shift_px, z0_index=0))()
        rot = m.apply_pose(d["df"], d["z"], d["z"], ident, m.EXP.df_Hz.shape[1:])
        S = np.array([rot[:, int(round(r)) - 1:int(round(r)) + 2, int(round(c)) - 1:int(round(c)) + 2].mean(axis=(1, 2)) for r, c in pos])
        z_pp = np.array([zmin_parab(d["z"], s) for s in S])
        if not np.isfinite(z_pp).all():
            print(f"  AVISO: sin mínimo interior en la Δf simulada de los puntos {[v for v, zz in zip(mol, z_pp) if not np.isfinite(zz)]}; n baja en los pares con ppafm")
        print(f"  punta de ppafm (menor residuo de P1b en esta cara; elegida con las mismas curvas que se evalúan): {b.klat_N_m} N/m, {b.carga_e} e, A = {b.amplitud_A} Å")
        zmap = np.array([[zmin_parab(d["z"], rot[:, r, c]) for c in range(rot.shape[2])] for r in range(rot.shape[1])])
        _, sd_pp, _ = sample(np.nan_to_num(zmap, nan=np.nanmean(zmap)), np.isfinite(zmap).astype(float), pos, C["holgura_lateral_px"])
        per_iso = {}
        for v, h in hm.items():
            valid = to_stack_frame(np.isfinite(h).astype(float), reg)
            img = to_stack_frame(np.nan_to_num(h, nan=0.0), reg)
            per_iso[v] = sample(img, valid, pos, C["holgura_lateral_px"])
        for i, vp in enumerate(mol):
            row = {"cara": face, "vp": vp, "fila_pila": pos[i, 0], "col_pila": pos[i, 1], "z_medida_rel_A": z_med[i] - z_med.mean(), "u_medida_A": u_med[i],
                   "z_ppafm_rel_A": z_pp[i] - np.nanmean(z_pp), "sd_ppafm_por_posicion_A": sd_pp[i],
                   "punta_ppafm": f"{b.klat_N_m} N/m, {b.carga_e} e, A={b.amplitud_A} Å"}
            for v, (val, sd, okk) in per_iso.items():
                row[f"z_iso{v}_rel_A"] = val[i] - val[okk].mean() if okk[i] else np.nan
                row[f"sd_iso{v}_por_posicion_A"] = sd[i]
            rows.append(row)
        for v, (val, sd, okk) in per_iso.items():
            val = np.where(okk, val, np.nan)
            for name, a, bb in (("medida–densidad", z_med, val), ("medida–ppafm", z_med, z_pp), ("densidad–ppafm", val, z_pp)):
                summ.append({"cara": face, "isovalor_ua": v, "par": name, **stats(a, bb),
                             "sd_medida_A": float(np.std(z_med, ddof=1)), "u_medida_media_A": float(u_med.mean()),
                             "sd_densidad_por_posicion_media_A": float(np.nanmean(sd[okk])), "sd_ppafm_por_posicion_media_A": float(np.nanmean(sd_pp))})
    tp, ts = pd.DataFrame(rows), pd.DataFrame(summ)
    tp.to_csv(ROOT / I["tabla_puntos"], index=False, float_format="%.4g"); ts.to_csv(ROOT / I["tabla"], index=False, float_format="%.4g")
    pd.set_option("display.width", 250)
    print(tp.drop(columns=["fila_pila", "col_pila", "punta_ppafm"]).round(2).to_string(index=False))
    print(ts.round(3).to_string(index=False))
    m.plots.style()
    faces = m.cfg["registro"]["caras"]; v0 = I["isovalores_ua"][0]
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.4), sharex=True, sharey=True)
    for ax, (col, lab) in zip(axs, ((f"z_iso{v0}_rel_A", f"superficie ρ = {v0} u.a. (DFT)"), ("z_ppafm_rel_A", "mínimo de Δf simulado (ppafm)"))):
        for f, mk in zip(faces, ("o", "s")):
            g = tp[tp.cara == f]
            ax.errorbar(g.z_medida_rel_A, g[col], xerr=g.u_medida_A, fmt=mk, ms=6, lw=1, color=m.plots.ACCENT if f == faces[0] else m.plots.MUTED, label=f"cara «{f}»")
            for _, r_ in g.iterrows():
                ax.annotate(str(int(r_.vp)), (r_.z_medida_rel_A, r_[col]), fontsize=6, xytext=(3, 3), textcoords="offset points")
        lim = [-0.6, 0.6]; ax.plot(lim, lim, color="k", lw=0.5, ls=":")
        ax.set(xlabel="altura medida del mínimo de Δf, relativa (Å)", title=lab); ax.legend(fontsize=7, frameon=False)
    axs[0].set_ylabel("altura predicha, relativa (Å)")
    fig.suptitle("scripts/p9_isodensidad.py · configs/simulacion.yaml (isodensidad) · M4, barrido 748, R = H · barras: semidiferencia bajada–subida · línea: identidad", fontsize=7, color=m.plots.MUTED)
    fig.savefig(ROOT / I["figura"], dpi=95)
    print("FIN")


if __name__ == "__main__":
    main()
