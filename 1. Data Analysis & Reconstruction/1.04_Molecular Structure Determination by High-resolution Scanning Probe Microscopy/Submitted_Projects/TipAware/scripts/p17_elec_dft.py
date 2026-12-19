"""Simulation with the DFT electrostatic potential and a dz² tip (as in Lieske 2025, p. 48) for H, NH2, OH and SH.

Usage:
  python -u scripts/p17_elec_dft.py malla       # grid box in the DFT frame (bohr) for Multiwfn
  scripts/p17_esp_malla.sh H NH2 OH SH          # Multiwfn: ESP on that grid (mode 5, with LIBRETA)
  (Multiwfn's point-list mode does not use LIBRETA: 5.5 points/s with 2 threads, ~10 h per group; abandoned.)
Note: with `--tip dz2`, ppafm uses a pure quadrupole (σ = 0.7 Å by default): the "−0.1" of `-q` is its coefficient in
ppafm's normalisation, not a charge (found in code review).
  python -u scripts/p17_elec_dft.py simular     # ppafm with the DFT potential (dz² tip) and without it, same grid
Criterion fixed before running. Outputs in sims/paquete3/elec_dft/<g>/<face>/df_k<k>_q<q>_A<a>.npz,
in the same frame and box as the v3 simulations (sims/paquete2/variantes_v3).

Checked conventions:
- Multiwfn, mode 100 (point list): coordinates in bohr; output in a.u. (3-point test, 16 Dec).
- ppafm 0.4.1: `generateElFF` flips the sign of what it reads ("energy to potential"): it expects the electron's
  potential energy. Multiwfn gives the potential φ (positive near the nuclei), so −φ is written, in eV and as XSF
  (see `write_hartree_xsf`: with cube the field comes out transposed).
- The potential grid is taken from FFLJ_z.xsf (n points, cell = n × step, origin (0, 0, −4) Å).
"""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import yaml
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))
from afmstruct import simulate as sim  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
V, P = cfg["variantes"], cfg["ppafm"]
GROUPS = ["H", "NH2", "OH", "SH"]
FACES = cfg["registro"]["caras"]
OUT = ROOT / "sims/paquete3/elec_dft"
V3 = ROOT / V["salida"]
BOHR = 0.529177210903
PASO, MARGEN, ZR = 0.3, 6.0, 10.0          # malla gruesa del potencial: paso (Å), margen lateral (Å), ±z (Å)
COMBOS = [(0.5, 0.0), (0.5, -0.1), (0.25, 0.0), (0.25, -0.1)]


def kabsch(a, b):
    """R, ca, cb con b ≈ (a − ca) @ R + cb (convención de filas)."""
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
    return R, ca, cb


def frames(g):
    """Geometría DFT y transformaciones DFT → marco de cada cara (v3)."""
    s, xd = sim.read_xyz(ROOT / "sims/paquete3/orca" / g / "opt.xyz")
    out = {}
    for f in FACES:
        sv, yv = sim.read_xyz(V3 / g / f"geometria_{f}.xyz")
        assert sv == s, f"{g}: orden atómico distinto entre DFT y v3"
        R, ca, cb = kabsch(xd, yv)
        out[f] = (R, ca, cb, float(np.sqrt((((xd - ca) @ R + cb - yv) ** 2).sum(1).mean())))
    return s, xd, out


def axes_arriba(g):
    s, xd, fr = frames(g)
    R, ca, cb, _ = fr["arriba"]
    y = (xd - ca) @ R + cb
    ax = [np.arange(y[:, i].min() - MARGEN, y[:, i].max() + MARGEN + 1e-9, PASO) for i in (0, 1)]
    ax.append(np.arange(-ZR, ZR + 1e-9, PASO))
    return ax, (R, ca, cb)


def puntos():
    for g in GROUPS:
        ax, (R, ca, cb) = axes_arriba(g)
        G = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        xd = (G - cb) @ R.T + ca                                          # marco arriba → marco DFT (Å)
        d = OUT / g; d.mkdir(parents=True, exist_ok=True)
        with open(d / "puntos_bohr.txt", "w") as fh:
            fh.write(f"{len(xd)}\n")
            np.savetxt(fh, xd / BOHR, fmt="%.6f")
        print(g, "puntos", len(xd), "malla", [len(a) for a in ax], flush=True)


PASO_CUBO, EXT = 0.45, 9.0                 # malla del potencial en el marco DFT: paso (Å) y margen alrededor de la molécula (Å)


def malla():
    for g in GROUPS:
        s, xd, _ = frames(g)
        o = xd.min(0) - EXT
        n = np.ceil((xd.max(0) + EXT - o) / PASO_CUBO).astype(int) + 1
        d = OUT / g; d.mkdir(parents=True, exist_ok=True)
        (d / "malla.txt").write_text(",".join(f"{v / BOHR:.6f}" for v in o) + "\n" + ",".join([f"{PASO_CUBO / BOHR:.6f}"] * 3) + "\n" + ",".join(map(str, n)) + "\n")
        print(g, "malla", n.tolist(), int(np.prod(n)), "puntos", flush=True)


def write_cube(path, symbols, xyz_A, origin_A, step_A, data):
    from ppafm.elements import ELEMENTS
    Z = {e[1]: e[0] for e in ELEMENTS}
    n = data.shape
    with open(path, "w") as fh:
        fh.write("C2 energia potencial del electron (-phi), Hartree\nmalla de las FF de ppafm\n")
        fh.write(f"{len(symbols)} " + " ".join(f"{v / BOHR:.6f}" for v in origin_A) + "\n")
        for i in range(3):
            vec = [0.0, 0.0, 0.0]; vec[i] = step_A[i] / BOHR
            fh.write(f"{n[i]} " + " ".join(f"{v:.6f}" for v in vec) + "\n")
        for e, p in zip(symbols, xyz_A):
            fh.write(f"{Z[e]} 0.0 " + " ".join(f"{v / BOHR:.6f}" for v in p) + "\n")
        flat = data.reshape(n[0], n[1], n[2])
        for i in range(n[0]):
            for j in range(n[1]):
                row = flat[i, j]
                for k0 in range(0, n[2], 6):
                    fh.write(" ".join(f"{v:.5e}" for v in row[k0:k0 + 6]) + "\n")


HARTREE_EV = 27.211386245988


def phi_nuc(P_A, xyz_A, Z, rmin_bohr=0.05, chunk=400000):
    """Potencial de los núcleos, Σ Z/r (u.a.), en puntos en Å; r acotado por debajo para no dividir por cero."""
    out = np.empty(len(P_A))
    for i in range(0, len(P_A), chunk):
        r = np.linalg.norm(P_A[i:i + chunk, None] - xyz_A[None], axis=2) / BOHR
        out[i:i + chunk] = (Z[None] / np.maximum(r, rmin_bohr)).sum(1)
    return out


def write_hartree_xsf(wd, energy_eV):
    """Energía potencial del electrón (eV) en la malla y el formato de FFLJ_z.xsf. Se usa XSF y no cube porque, en
    ppafm 0.4.1, `loadCUBE` devuelve el orden (z, y, x) y `generateElFF` lo trata como (x, y, z): con cube el campo
    sale traspuesto (comprobado el 16-12 con un potencial de cargas puntuales). Para XSF no hay conversión de
    unidades al leer (cube sí multiplica por Hartree2eV), así que aquí se escribe en eV."""
    from ppafm import io as pio
    _, lvec, _, head = pio.loadXSFData(str(wd / "FFLJ_z.xsf"))
    pio.saveXSFData(str(wd / "hartree.xsf"), energy_eV, lvec, head=head)


def run(cmd, wd, log):
    with open(wd / log, "w") as fh:
        subprocess.run(cmd, cwd=wd, stdout=fh, stderr=subprocess.STDOUT, check=True,
                       env={**__import__("os").environ, "OMP_NUM_THREADS": "2"})


def simular():
    from ppafm import io as pio
    for g in GROUPS:
        res = OUT / g / "esp.cub"
        if not res.exists():
            print(g, "falta", res); continue
        from afmstruct.cube import read_cube
        c = read_cube(res)
        s, xd, fr = frames(g)
        # v2 (revisión de C2): la parte nuclear de φ (Z/r) es singular y la interpolación lineal desde 0,45 Å la falsea
        # (~15 % de Fz a 3 Å, distinto según Z). Se resta en la malla gruesa, se interpola el resto (suave) y se suma
        # de nuevo, analítica, en la malla fina de ppafm.
        Zs = np.array([{"H": 1, "C": 6, "N": 7, "O": 8, "S": 16}[e] for e in s], float)
        ax = c.axes_A()
        Gc = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
        resto = c.data - phi_nuc(Gc, xd, Zs).reshape(c.data.shape)
        interp = RegularGridInterpolator(ax, resto, bounds_error=False, fill_value=0.0)   # marco DFT, Å
        for f in FACES:
            wd = OUT / g / f; wd.mkdir(parents=True, exist_ok=True)
            if all((wd / f"df_k{k}_q{q}_A{a:.2f}.npz").exists() for k, q in COMBOS for a in P["amplitudes_A"]):
                continue
            R, ca, cb, rmsd = fr[f]
            y = (xd - ca) @ R + cb
            lo = np.load(V3 / "H" / f / "df_A1.25.npz")["lo"]
            shutil.copy(V3 / g / f"{f}_desajuste" / "params.ini", wd / "params.ini")
            sim.write_xyz(wd / "mol.xyz", s, y - np.array([lo[0], lo[1], 0.0]))
            run(["ppafm-generate-ljff", "-i", "mol.xyz"], wd, "ljff.log")
            F, lvec, nd, _ = pio.loadXSFData(str(wd / "FFLJ_z.xsf"))       # (nx, ny, nz)
            n = np.array(F.shape); step = np.array([lvec[1][0], lvec[2][1], lvec[3][2]]) / n
            org = np.array(lvec[0])
            gx = [org[i] + np.arange(n[i]) * step[i] for i in range(3)]
            Gs = np.stack(np.meshgrid(*gx, indexing="ij"), -1).reshape(-1, 3) + np.array([lo[0], lo[1], 0.0])  # marco de la cara
            Gd = (Gs - cb) @ R.T + ca                                       # marco de la cara → DFT
            # Fuera del cubo de Multiwfn el potencial total se toma 0 (molécula neutra, ≥ 9 Å de los átomos). Sin esta
            # máscara, la v2 dejaba fuera del cubo los núcleos desnudos (resto = 0 + ΣZ/r): campo 30–190 veces mayor.
            dentro = np.all([(Gd[:, i] >= ax[i][0]) & (Gd[:, i] <= ax[i][-1]) for i in range(3)], axis=0)
            phi = np.where(dentro, interp(Gd) + phi_nuc(Gd, xd, Zs), 0.0).reshape(tuple(n))
            write_hartree_xsf(wd, -phi * HARTREE_EV)
            run(["ppafm-generate-elff", "-i", "hartree.xsf", "--tip", "dz2"], wd, "elff.log")
            for k, q in COMBOS:
                amps = P["amplitudes_A"]
                run(["ppafm-relaxed-scan", "-k", str(k), "-q", str(q)], wd, f"scan_k{k}_q{q}.log")
                run(["ppafm-plot-results", "-k", str(k), "-q", str(q), "--arange", str(min(amps)), str(max(amps)), str(len(amps)),
                     "--df", "--save_df"], wd, f"plot_k{k}_q{q}.log")
                for a in amps:
                    Fd, lv, _, _ = pio.loadXSFData(str(wd / f"Q{q:.2f}K{k:.2f}" / f"Amp{a:.2f}" / "df.xsf"))
                    df = np.transpose(Fd, (2, 1, 0))
                    z = lv[0][2] + np.arange(df.shape[0]) * P["paso_z_A"]
                    np.savez_compressed(wd / f"df_k{k}_q{q}_A{a:.2f}.npz", df=df, z=z, lo=lo)
            print(g, f, "simulada; rmsd DFT→v3", round(rmsd, 3), "Å; |φ| máx en la malla", float(np.abs(phi).max()), flush=True)


if __name__ == "__main__":
    {"puntos": puntos, "malla": malla, "simular": simular}[sys.argv[1]]()
