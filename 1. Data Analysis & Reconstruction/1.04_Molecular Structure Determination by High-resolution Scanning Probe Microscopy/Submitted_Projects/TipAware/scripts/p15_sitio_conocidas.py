"""The site method applied to measured molecules of known structure (TOAT and H2Pc, BNL Box).

Usage: python -u scripts/p15_sitio_conocidas.py
For each molecule ONE site atom is changed (TOAT: a carbonyl O by S, NH, exocyclic CH2 or sp3 CH2;
H2Pc: a meso N by CH) and we ask whether the method, with the pose of the true molecule (p12), prefers the truth.
As for molecule 4: per-slice ZNCC of Δf in a crop of `radio_A` around the site, common local shift of
± `busqueda_local_px` and a height offset per candidate. All candidates are simulated in the same frame and box
as the truth (superposed by Kabsch on the common skeleton).
Criterion fixed before running.
"""
import ast
from types import SimpleNamespace
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from rdkit import Chem
from rdkit.Chem import rdFMCS
from scipy import ndimage as ndi

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402
from afmstruct.score import apply_pose, zncc  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
S, P, REG = cfg["sitio_conocidas"], cfg["ppafm"], cfg["conocidas_registro"]
OUT = ROOT / S["salida"]
SIMS = ROOT / REG["salida"]
PX = P["paso_xy_A"]
METHOD = [(P["klat_N_m"], P["charge"])]


class Pose:
    def __init__(self, row):
        self.mirror, self.angle_deg = bool(row.espejo), float(row.angulo)
        self.shift_px = tuple(ast.literal_eval(row.desplazamiento_px)) if isinstance(row.desplazamiento_px, str) else tuple(row.desplazamiento_px)
        self.z0_index = float(row.z0_indice)


def true_geometry(mol, face):
    return sim.read_xyz(SIMS / mol / f"geometria_{face}.xyz")


def box_of(y):
    m = P["margen_A"]
    return (y[:, :2].min(0) - m, y[:, :2].max(0) + m)


def kabsch_onto(s_var, x_var, smi_var, y_ref, smi_ref):
    """Superpone la variante sobre la verdad con el esqueleto común máximo (átomos pesados)."""
    a, b = Chem.MolFromSmiles(smi_var), Chem.MolFromSmiles(smi_ref)
    mcs = rdFMCS.FindMCS([a, b], ringMatchesRingOnly=True, completeRingsOnly=False, timeout=20)
    q = Chem.MolFromSmarts(mcs.smartsString)
    ia, ib = a.GetSubstructMatch(q), b.GetSubstructMatch(q)
    Pm, Qm = x_var[list(ia)], y_ref[list(ib)]
    pc, qc = Pm.mean(0), Qm.mean(0)
    U, _, Vt = np.linalg.svd((Pm - pc).T @ (Qm - qc))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    out = (x_var - pc) @ R + qc
    return out, float(np.sqrt(((out[list(ia)] - Qm) ** 2).sum(1).mean())), len(ia)


def simulate(args):
    mol, face, name, smi = args
    d = OUT / mol / name / face
    if all((d / f"df_A{a:.2f}.npz").exists() for a in P["amplitudes_A"]):
        return mol, face, name, None
    s_ref, y_ref = true_geometry(mol, face)
    truth = name.endswith("verdad")
    if truth:
        s, y, rmsd, nm = s_ref, y_ref, 0.0, sum(e != "H" for e in s_ref)
    else:
        s, x0 = sim.embed(smi, cfg["semilla"])
        x, _ = sim.xtb_optimize(s, x0, OUT / mol / name / f"xtb_{face}", 2, cfg["xtb"]["metodo"])
        y, rmsd, nm = kabsch_onto(s, x, smi, y_ref, S["moleculas"][mol]["variantes"][[k for k in S["moleculas"][mol]["variantes"] if k.endswith("verdad")][0]])
    (OUT / mol / name).mkdir(parents=True, exist_ok=True)
    sim.write_xyz(OUT / mol / name / f"geometria_{face}.xyz", s, y, f"{mol} {name} {face}")
    stacks, lo = sim.run_ppafm_grid(s, y, np.zeros(len(s)), d, P, METHOD, 2, box=box_of(y_ref))
    for (k, q, a), st in stacks.items():
        np.savez_compressed(d / f"df_A{a:.2f}.npz", df=st.df_Hz, z=st.z_A, lo=lo)
    return mol, face, name, (rmsd, nm)


def site_xy(mol, face):
    """Centro del sitio en px de la simulación (col, fila): media de los átomos `centro_atomos` de la verdad."""
    s, y = true_geometry(mol, face)
    lo = box_of(y)[0]
    c = y[S["moleculas"][mol]["centro_atomos"], :2].mean(0) - lo
    return c / PX


def scores(args):
    mol, face, amp, pose_row = args
    e = np.load(SIMS / mol / "experimento_remuestreado.npz")
    exp, zexp = e["df"], e["z"]
    shape = exp.shape[1:]
    pose = Pose(pose_row)
    names = list(S["moleculas"][mol]["variantes"])
    ref = np.load(OUT / mol / names[0] / face / f"df_A{amp:.2f}.npz")
    zs = ref["z"]; dz = zs[1] - zs[0]
    cx, cy = site_xy(mol, face)
    marker = np.zeros_like(ref["df"], dtype=np.float32)
    marker[:, int(round(cy)) - 2:int(round(cy)) + 3, int(round(cx)) - 2:int(round(cx)) + 3] = 1
    mk = ndi.gaussian_filter(apply_pose(marker, zs, zexp, pose, shape, fill="constant")[0], 2)
    if mk.max() <= 0:
        return []
    sy, sx = np.unravel_index(np.argmax(mk), mk.shape)
    m = S["busqueda_local_px"]
    r = min(int(round(S["radio_A"] / PX)), sy - m, sx - m, shape[0] - 1 - sy - m, shape[1] - 1 - sx - m)
    if r < 12:
        return [{"molecula": mol, "cara": face, "amplitud_A": amp, "aviso": f"sitio junto al borde (radio {r} px)"}]
    obs = exp[:, sy - r:sy + r + 1, sx - r:sx + r + 1]
    ident = Pose(pose_row); ident.z0_index = 0
    rel = (zexp - zexp[0]) / dz
    rows = []
    for name in names:
        d = np.load(OUT / mol / name / face / f"df_A{amp:.2f}.npz")
        rot = apply_pose(d["df"], d["z"], d["z"], ident, shape)
        best, boff = None, 0.0
        for off in S["desfases_z_A"]:
            q = pose.z0_index + off / dz + rel
            if q.min() < 0 or q.max() > len(d["z"]) - 1:
                continue
            lo = np.clip(np.floor(q).astype(int), 0, len(d["z"]) - 2); w = (q - lo)[:, None, None]
            st = (1 - w) * rot[lo] + w * rot[lo + 1]
            for dy in range(-m, m + 1):
                for dx in range(-m, m + 1):
                    c = st[:, sy - r + dy:sy + r + 1 + dy, sx - r + dx:sx + r + 1 + dx]
                    per = np.array([zncc(a, b) for a, b in zip(obs, c)])
                    if best is None or per.mean() > best.mean():
                        best, boff = per, off
        for k, v in enumerate(best):
            rows.append({"molecula": mol, "cara": face, "amplitud_A": amp, "candidata": name, "corte": k, "z_A": float(zexp[k]),
                         "zncc": float(v), "desfase_z_A": boff, "sitio_fila": int(sy), "sitio_col": int(sx), "radio_px": int(r),
                         "zncc_pose_global": float(pose_row.zncc_local)})
    return rows


def main():
    jobs = [(mol, f, n, smi) for mol, md in S["moleculas"].items() for f in cfg["registro"]["caras"] for n, smi in md["variantes"].items()]
    with Pool(S["n_procesos"]) as p:
        for mol, f, n, info in p.imap_unordered(simulate, jobs):
            print("simulada", mol, f, n, "" if info is None else f"rmsd esqueleto {info[0]:.3f} Å sobre {info[1]} átomos", flush=True)
    # Comprobación: la verdad re-simulada debe coincidir con la simulación usada en el registro (p12)
    for mol in S["moleculas"]:
        tname = [k for k in S["moleculas"][mol]["variantes"] if k.endswith("verdad")][0]
        a = np.load(OUT / mol / tname / "abajo" / "df_A0.50.npz")["df"]; b = np.load(SIMS / mol / "abajo" / "df_A0.50.npz")["df"]
        print(mol, "verdad re-simulada frente a p12: forma", a.shape, b.shape, "máx |dif| Hz",
              float(np.abs(a - b).max()) if a.shape == b.shape else "formas distintas", flush=True)
    reg = pd.read_csv(ROOT / REG["tabla"])
    best = reg.sort_values("zncc_local", ascending=False).groupby(["molecula", "cara", "amplitud_A"]).head(1)
    sjobs = [(r.molecula, r.cara, r.amplitud_A, SimpleNamespace(**r._asdict())) for r in best.itertuples() if r.molecula in S["moleculas"]]
    with Pool(S["n_procesos"]) as p:
        rows = [x for rs in p.map(scores, sjobs) for x in rs]
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / S["tabla_cortes"], index=False, float_format="%.5g")
    out = []
    for (mol, face, amp), g in t.dropna(subset=["candidata"]).groupby(["molecula", "cara", "amplitud_A"]):
        pv = g.pivot(index="corte", columns="candidata", values="zncc")
        tname = [c for c in pv.columns if c.endswith("verdad")][0]
        gp = float(g.zncc_pose_global.iloc[0])
        for c in pv.columns:
            dif = pv[tname] - pv[c]
            out.append({"molecula": mol, "cara": face, "amplitud_A": amp, "zncc_pose_global": gp, "candidata": c,
                        "zncc_sitio_media": float(pv[c].mean()), "verdad_menos_candidata": float(dif.mean()),
                        "sd_entre_cortes": float(dif.std(ddof=1)), "cortes_a_favor_verdad": int((dif > 0).sum()), "n_cortes": len(dif),
                        "desfase_z_A": float(g[g.candidata == c].desfase_z_A.iloc[0])})
    o = pd.DataFrame(out)
    o.to_csv(ROOT / S["tabla"], index=False, float_format="%.4g")
    pd.set_option("display.width", 220)
    print(o.round(4).to_string(index=False))
    print("FIN")


if __name__ == "__main__":
    main()
