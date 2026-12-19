"""Per-atom descriptors on known molecules and their relation to the element and to the DFT density.

Usage: python -u scripts/p13_descriptores_atomo.py
Inputs: pose from `p12_registro_conocidas.py` (results/tables/p12_poses_conocidas.json); stack resampled to the
simulation step; simulation geometry; ORCA calculations (sims/paquete4/orca/<mol>/: sp.out with Hirshfeld charges,
Multiwfn CPprop.txt, density.cub and totesp.cub). Criterion fixed before measuring.

Per heavy atom:
- measured (3×3 px mean at the atom position, on the measured stack): Δf and −LoG in the central slice; Δf and −LoG in
  the first slice; current in the central slice; height of the Δf minimum (if the stack crosses it there).
- DFT: Hirshfeld charge; density and electrostatic potential 3 Å above the atom (normal to the molecular plane);
  mean ρ, ∇²ρ and ellipticity at the critical points of its bonds to heavy atoms.
- geometry: distance to the molecule centroid and number of heavy neighbours.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem
from scipy import ndimage as ndi
from scipy.stats import spearmanr

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402
from afmstruct.cube import read_cube  # noqa: E402
from afmstruct.features import zmin_map  # noqa: E402
from afmstruct.preprocess import Stack  # noqa: E402
from afmstruct.score import apply_pose, log_stack  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
R, A, P, ML = cfg["conocidas_registro"], cfg["conocidas_atomos"], cfg["ppafm"], cfg["metrica_local"]
SIMS = ROOT / R["salida"]; ORCA = ROOT / A["salida_orca"]
PX = P["paso_xy_A"]; SIG = ML["log_sigma_A"] / PX
COV = {"H": 0.31, "C": 0.76, "N": 0.71, "O": 0.66, "S": 1.05}
RNG = np.random.default_rng(cfg["semilla"])


def pose_obj(d):
    return type("R", (), dict(mirror=bool(d["espejo"]), angle_deg=float(d["angulo"]), shift_px=tuple(int(v) for v in d["desplazamiento_px"]),
                              z0_index=int(d["z0_indice"])))()


def sim_to_exp(mol, pose, shape):
    """Transformación afín (px simulados → px de la pila medida remuestreada) ajustada con marcadores puntuales."""
    d = np.load(SIMS / mol / pose["cara"] / f"df_A{pose['amplitud_A']:.2f}.npz")
    ny, nx = d["df"].shape[1:]
    src = np.array([[nx * fx, ny * fy] for fx in (0.3, 0.5, 0.7) for fy in (0.3, 0.5, 0.7)])
    reg = pose_obj(pose); reg.z0_index = 0
    dst = []
    for x0, y0 in src:
        m = np.zeros((2, ny, nx), np.float32); m[:, int(y0) - 2:int(y0) + 3, int(x0) - 2:int(x0) + 3] = 1
        img = ndi.gaussian_filter(apply_pose(m, d["z"][:2], d["z"][:1], reg, shape, fill="constant")[0], 2)
        dst.append(np.unravel_index(np.argmax(img), img.shape)[::-1] if img.max() > 0 else (np.nan, np.nan))
    dst = np.array(dst, float); ok = np.isfinite(dst[:, 0])
    M, *_ = np.linalg.lstsq(np.c_[src[ok], np.ones(ok.sum())], dst[ok], rcond=None)
    resid = float(np.abs(np.c_[src[ok], np.ones(ok.sum())] @ M - dst[ok]).max())
    return M, resid


def hirshfeld(out):
    t = out.read_text(errors="ignore"); i = t.rfind("HIRSHFELD ANALYSIS")
    return np.array([float(m.group(1)) for m in re.finditer(r"^\s*\d+\s+[A-Z][a-z]?\s+(-?\d+\.\d+)\s+-?\d+\.\d+", t[i:i + 20000], re.M)])


def cps(path):
    out = []
    for b in re.split(r"-{5,}\s+CP\s+\d+,\s+Type ", path.read_text(errors="ignore"))[1:]:
        g = lambda k: float(re.search(re.escape(k) + r":\s*(\S+)", b).group(1))  # noqa: E731
        out.append((b[:6], np.array(re.search(r"Position \(Angstrom\):\s+(\S+)\s+(\S+)\s+(\S+)", b).groups(), float),
                    g("Density of all electrons"), g("Laplacian of electron density"), g("Ellipticity of electron density")))
    return out


def sample_cube(c, pts):
    ax = c.axes_A()
    idx = [np.interp(pts[:, i], ax[i], np.arange(len(ax[i]))) for i in range(3)]
    return ndi.map_coordinates(c.data, idx, order=1, mode="nearest")


def atom_positions(mol, pose, shape):
    """Posiciones (col, fila) en la pila medida y elementos de los átomos pesados, para una pose."""
    M, resid = sim_to_exp(mol, pose, shape)
    s, y = sim.read_xyz(SIMS / mol / f"geometria_{pose['cara']}.xyz")
    lo = y[:, :2].min(0) - P["margen_A"]
    xy = np.c_[(y[:, :2] - lo) / PX, np.ones(len(y))] @ M
    heavy = np.array(s) != "H"
    return xy[heavy], np.array(s)[heavy]


def poses_equivalent(mol, p1, p2, shape, tol_A=0.7):
    """Fracción de átomos pesados de la pose 1 con un átomo del MISMO elemento de la pose 2 a menos de tol_A.
    Si es ≥ 0,9 las dos poses asignan los mismos elementos a los mismos sitios (equivalentes por simetría)."""
    a, ea = atom_positions(mol, p1, shape); b, eb = atom_positions(mol, p2, shape)
    d = np.linalg.norm(a[:, None] - b[None], axis=2) * PX
    same = ea[:, None] == eb[None]
    return float((np.where(same, d, np.inf).min(1) < tol_A).mean())


def per_atom(mol, pose):
    e = np.load(SIMS / mol / "experimento_remuestreado.npz"); df, z = e["df"], e["z"]
    st = Stack.load(ROOT / R["pilas"], R["carpetas"][mol])
    cur = np.stack([ndi.zoom(s, st.dx_A / PX, order=1) for s in st.current])[:, :df.shape[1], :df.shape[2]]
    elog = log_stack(df, SIG); kmid = len(z) // 2
    noise = np.median(st.noise_Hz)
    zm = zmin_map(df, z, noise, 1.5, 20, cfg["semilla"])
    M, resid = sim_to_exp(mol, pose, df.shape[1:])
    s, y = sim.read_xyz(SIMS / mol / f"geometria_{pose['cara']}.xyz")
    lo = y[:, :2].min(0) - P["margen_A"]
    pxy = np.c_[(y[:, :2] - lo) / PX, np.ones(len(y))] @ M          # (col, fila) en la pila medida
    heavy = np.where(np.array(s) != "H")[0]
    # Geometría de ORCA en el mismo orden atómico (mismo SMILES y semilla): Kabsch sobre la geometría de la simulación
    so, xo = sim.read_xyz(ORCA / mol / "opt.xyz")
    assert so == s, "el orden atómico de ORCA y de la simulación no coincide"
    pc, qc = xo.mean(0), y.mean(0)
    U, _, Vt = np.linalg.svd((xo - pc).T @ (y - qc)); Rm = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    q = hirshfeld(ORCA / mol / "sp.out")
    dmat = np.linalg.norm(xo[:, None] - xo[None], axis=2)
    bonded = {i: [j for j in heavy if j != i and dmat[i, j] < 1.25 * (COV[s[i]] + COV[s[j]])] for i in heavy}
    cp = [c for c in cps(ORCA / mol / "CPprop.txt") if c[0] == "(3,-1)"] if (ORCA / mol / "CPprop.txt").exists() else []
    # normal al plano molecular en el marco de ORCA, apuntando hacia la punta (+z de la simulación)
    _, _, vt = np.linalg.svd(xo[heavy] - xo[heavy].mean(0)); nrm = vt[2]
    up = Rm @ np.array([0, 0, 1.0])             # el +z de la simulación (hacia la punta), expresado en el marco de ORCA
    if up @ nrm < 0:
        nrm = -nrm
    dens = read_cube(ORCA / mol / "density.cub") if (ORCA / mol / "density.cub").exists() else None
    esp = read_cube(ORCA / mol / "totesp.cub") if (ORCA / mol / "totesp.cub").exists() else None
    cen = xo[heavy].mean(0)
    rows = []
    for i in heavy:
        cx, cy = pxy[i]; r0, c0 = int(round(cy)), int(round(cx))
        inside = 1 <= r0 < df.shape[1] - 1 and 1 <= c0 < df.shape[2] - 1
        box = (slice(r0 - 1, r0 + 2), slice(c0 - 1, c0 + 2))
        row = {"molecula": mol, "atomo": int(i), "elemento": s[i], "hetero": s[i] != "C", "dentro": inside,
               "dist_centroide_A": float(np.linalg.norm(xo[i] - cen)), "vecinos_pesados": len(bonded[i]),
               "q_hirshfeld": float(q[i]) if len(q) == len(s) else np.nan}
        if inside:
            row.update({"df_mid_Hz": float(df[kmid][box].mean()), "log_mid": float(elog[kmid][box].mean()),
                        "df_cerca_Hz": float(df[0][box].mean()), "log_cerca": float(elog[0][box].mean()),
                        "I_mid_nA": float(cur[kmid][box].mean()) if cur.shape[1:] == df.shape[1:] else np.nan,
                        "zstar_A": float(np.nanmean(zm.z_star_A[box])) if zm.valid[box].any() else np.nan})
        bcp = []
        for j in bonded[i]:
            mid = (xo[i] + xo[j]) / 2
            if cp:
                k = int(np.argmin([np.linalg.norm(c[1] - mid) for c in cp]))
                if np.linalg.norm(cp[k][1] - mid) < 0.5:
                    bcp.append(cp[k])
        row.update({"rho_bcp_media": float(np.mean([b[2] for b in bcp])) if bcp else np.nan,
                    "lap_bcp_media": float(np.mean([b[3] for b in bcp])) if bcp else np.nan,
                    "elip_bcp_media": float(np.mean([b[4] for b in bcp])) if bcp else np.nan})
        pt = (xo[i] + 3.0 * nrm)[None]
        row["rho_3A"] = float(sample_cube(dens, pt)[0]) if dens is not None else np.nan
        row["esp_3A"] = float(sample_cube(esp, pt)[0]) if esp is not None else np.nan
        rows.append(row)
    return pd.DataFrame(rows), resid


def auc(score, y):
    pos, neg = score[y], score[~y]
    if len(pos) == 0 or len(neg) == 0:
        return np.nan
    return float((pos[:, None] > neg[None]).mean() + 0.5 * (pos[:, None] == neg[None]).mean())


def logistic_fit(X, y, l2=1e-2, it=500):
    w = np.zeros(X.shape[1] + 1); Xb = np.c_[X, np.ones(len(X))]
    for _ in range(it):                                   # Newton con regularización ligera
        p = 1 / (1 + np.exp(-Xb @ w)); W = p * (1 - p)
        H = Xb.T @ (Xb * W[:, None]) + l2 * np.eye(len(w)); g = Xb.T @ (p - y) + l2 * w
        w -= np.linalg.solve(H, g)
    return w


def lomo(t, feats):
    """Entrena en una molécula y evalúa en la otra; AUC en la de prueba con intervalo por bootstrap por átomo."""
    out = []
    for test in t.molecula.unique():
        tr, te = t[t.molecula != test], t[t.molecula == test]
        if tr.hetero.nunique() < 2 or te.hetero.nunique() < 2:
            continue
        w = logistic_fit(tr[feats].to_numpy(float), tr.hetero.to_numpy(float))
        sc = np.c_[te[feats].to_numpy(float), np.ones(len(te))] @ w
        y = te.hetero.to_numpy(bool)
        boots = [auc(sc[i], y[i]) for i in (RNG.integers(0, len(y), len(y)) for _ in range(2000))]
        out.append({"prueba": test, "variables": "+".join(feats), "auc": auc(sc, y), "auc_ic_inf": float(np.nanpercentile(boots, 2.5)),
                    "auc_ic_sup": float(np.nanpercentile(boots, 97.5)), "n": len(y), "n_hetero": int(y.sum()),
                    "mayoritaria": float(max(y.mean(), 1 - y.mean()))})
    return out


def holm(p):
    p = np.asarray(p); o = np.argsort(p); m = len(p); adj = np.empty(m)
    run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def main():
    poses = json.loads((ROOT / R["poses"]).read_text())
    frames, info = [], {}
    for mol in R["carpetas"]:
        t, resid = per_atom(mol, poses[mol]["mejor"])
        b, d = poses[mol]["mejor"], poses[mol]["mejor_distinta"]
        shape = np.load(SIMS / mol / "experimento_remuestreado.npz")["df"].shape[1:]
        eq = poses_equivalent(mol, b, d, shape) if d else np.nan
        info[mol] = {"residuo_afin_px": resid, "zncc_mejor": b["zncc_local"], "zncc_mejor_distinta": d["zncc_local"] if d else None,
                     "coincidencia_de_elementos_entre_poses": eq}
        print(mol, f"coincidencia de elementos entre la mejor pose y la mejor distinta: {eq:.2f} (≥ 0,90: equivalentes)", flush=True)
        print(mol, f"átomos pesados {len(t)}, dentro de la imagen {int(t.dentro.sum())}, heteroátomos {int(t.hetero.sum())}; "
              f"residuo afín {resid:.2f} px; pose mejor {b['zncc_local']:.3f} frente a la mejor distinta {d['zncc_local'] if d else float('nan'):.3f}", flush=True)
        frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    t.to_csv(ROOT / "results/tables/p13_descriptores_atomo.csv", index=False, float_format="%.5g")
    u = t[t.dentro].copy()
    med = ["df_mid_Hz", "log_mid", "df_cerca_Hz", "log_cerca", "I_mid_nA", "zstar_A"]
    for c in med + ["dist_centroide_A", "vecinos_pesados"]:
        u[c + "_z"] = u.groupby("molecula")[c].transform(lambda v: (v - v.mean()) / (v.std() or 1))
    res = lomo(u, ["df_mid_Hz_z", "log_mid_z"]) + lomo(u, ["dist_centroide_A_z"]) + lomo(u, ["vecinos_pesados_z"])
    r = pd.DataFrame(res); r.to_csv(ROOT / "results/tables/p13_separacion_elemento.csv", index=False, float_format="%.4g")
    pd.set_option("display.width", 200)
    print(r.round(3).to_string(index=False))
    dft = ["q_hirshfeld", "rho_3A", "esp_3A", "rho_bcp_media", "lap_bcp_media", "elip_bcp_media"]
    cr = []
    for a in med:
        for b in dft:
            v = u[[a + "_z", b, "molecula"]].dropna()
            if len(v) < 8:
                continue
            bz = v.groupby("molecula")[b].transform(lambda x: (x - x.mean()) / (x.std() or 1))
            rho, p = spearmanr(v[a + "_z"], bz)
            boots = []
            for _ in range(1000):
                ii = RNG.integers(0, len(v), len(v)); boots.append(spearmanr(v[a + "_z"].to_numpy()[ii], bz.to_numpy()[ii])[0])
            cr.append({"medido": a, "dft": b, "n": len(v), "spearman": rho, "ic_inf": float(np.nanpercentile(boots, 2.5)),
                       "ic_sup": float(np.nanpercentile(boots, 97.5)), "p": p})
    c = pd.DataFrame(cr)
    if len(c):
        c["p_holm"] = holm(c.p.to_numpy()); c = c.sort_values("p")
    c.to_csv(ROOT / "results/tables/p13_correlaciones_dft.csv", index=False, float_format="%.4g")
    print(c.head(12).round(3).to_string(index=False))
    (ROOT / "results/tables/p13_info.json").write_text(json.dumps(info, indent=1))
    print("FIN")


if __name__ == "__main__":
    main()
