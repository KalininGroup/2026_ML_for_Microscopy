"""Height map z* (height of the Δf minimum) at the site of molecule 4, measured against simulated for the 10 groups R.

Usage: python -u scripts/p19_zstar_sitio.py
Criterion fixed before computing. Reuses the pose and site crop of `p4_aplicacion_sitio.py` (variant R = H v3,
A = 1.25 Å, all 11 slices) and `features.zmin_map`.
Output: results/tables/p19_zstar_sitio.csv.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct.features import zmin_map  # noqa: E402
from afmstruct.score import apply_pose  # noqa: E402

spec = importlib.util.spec_from_file_location("p4", ROOT / "scripts/p4_aplicacion_sitio.py")
p4 = importlib.util.module_from_spec(spec); spec.loader.exec_module(p4)
AMP, M = 1.25, 4
V3 = p4.OUT
VARIANTES = {"metodo": (V3, "df_A1.25.npz"), "k0.25": (V3, "df_k0.25_q0.0_A1.25.npz"),
             "q-0.1": (V3, "df_k0.5_q-0.1_A1.25.npz"), "indep43": (ROOT / p4.V["independiente"]["salida"], "df_A1.25.npz")}


def zsim(folder, g, face, name, reg, shape):
    d = np.load(folder / g / face / name)
    zm = zmin_map(d["df"], d["z"], 0.0, 1.5, 0)
    z = np.where(zm.valid, zm.z_star_A, np.nan)
    two = np.stack([np.nan_to_num(z, nan=0.0), np.nan_to_num(z, nan=0.0)])
    msk = np.stack([zm.valid.astype(float)] * 2)
    ident = type("R", (), dict(mirror=reg.mirror, angle_deg=reg.angle_deg, shift_px=reg.shift_px, z0_index=0))()
    zz = apply_pose(two, np.array([0.0, 1.0]), np.array([0.0]), ident, shape, fill="constant")[0]
    mm = apply_pose(msk, np.array([0.0, 1.0]), np.array([0.0]), ident, shape, fill="constant")[0]
    return np.where(mm > 0.99, zz, np.nan)


def rms(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 50:
        return np.nan
    d = a[ok] - b[ok]
    return float(np.sqrt(((d - d.mean()) ** 2).mean()))


def main():
    E = p4.EXP
    zm = zmin_map(E.df_Hz, E.z_A, np.median(E.noise_Hz), 1.5, 20, 42)
    zexp = np.where(zm.valid, zm.z_star_A, np.nan)
    site = pd.read_csv(ROOT / "results/tables/p4_aplicacion_M4_sitio.csv")
    rows = []
    for face in p4.FACES:
        _, _, reg = p4.pose((face, AMP, slice(None)))
        r = site[(site.cara == face) & (site.amplitud_A == AMP) & (site.pose_con_cortes == "todos")].iloc[0]
        sy, sx, rad = int(r.sitio_fila), int(r.sitio_col), int(r.radio_px)
        ex = zexp[sy - rad:sy + rad + 1, sx - rad:sx + rad + 1]
        for g in p4.GROUPS:
            for vn, (folder, name) in VARIANTES.items():
                zs = zsim(folder, g, face, name, reg, E.df_Hz.shape[1:])
                best = min((rms(ex, zs[sy - rad + dy:sy + rad + 1 + dy, sx - rad + dx:sx + rad + 1 + dx]), dy, dx)
                           for dy in range(-M, M + 1) for dx in range(-M, M + 1))
                rows.append({"cara": face, "grupo": g, "variante": vn, "rms_A": best[0], "dy": best[1], "dx": best[2],
                             "zncc_pose": reg.score})
            print(face, g, "hecho", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results/tables/p19_zstar_sitio.csv", index=False, float_format="%.4g")
    pv = t[t.variante == "metodo"].pivot(index="grupo", columns="cara", values="rms_A").round(4)
    print(pv.sort_values("abajo").to_string())
    for face in p4.FACES:
        m = t[(t.cara == face) & (t.variante == "metodo")].sort_values("rms_A")
        b, s2 = m.iloc[0], m.iloc[1]
        spread = (t[(t.cara == face) & (t.grupo == b.grupo)].rms_A - b.rms_A).abs().max()
        print(f"{face}: mejor {b.grupo} {b.rms_A:.4f}, segundo {s2.grupo} {s2.rms_A:.4f}, ventaja {s2.rms_A - b.rms_A:.4f}, "
              f"dispersión molesta del mejor {spread:.4f}")
    print("FIN")


if __name__ == "__main__":
    main()
