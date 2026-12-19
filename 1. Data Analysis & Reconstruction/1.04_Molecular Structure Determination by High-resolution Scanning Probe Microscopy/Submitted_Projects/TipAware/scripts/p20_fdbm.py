"""Full-density-based model (Pauli repulsion from the overlap of DFT densities) with ppafm.

Usage:
  python -u scripts/p20_fdbm.py prueba     # step (1): tip (CO) and sample (molecule 4, R = H, face down) densities on
                                           # the ppafm grid and Pauli energy; criterion fixed before running
FDBM parameters: A = 12, β = 1.2 (ppafm 2024, sec. 2.2.4). Multiwfn densities (a.u., e/bohr³) converted to e/Å³.
The tip density has the O (probe particle) at the grid origin and is wrapped periodically, because ppafm convolves
it by FFT with the sample's (convention checked in this same step).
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
from afmstruct.cube import read_cube  # noqa: E402

cfg = yaml.safe_load(open(ROOT / "configs/simulacion.yaml"))
V3 = ROOT / cfg["variantes"]["salida"]
OUT = ROOT / "sims/paquete6"
BOHR = 0.529177210903
A_PAULI, B_PAULI, CUTOFF = 12.0, 1.2, 100.0


def multiwfn_density(wfx, origin_A, step_A, n, out_cube):
    """Densidad en una malla regular (modo 5 de Multiwfn: origen, paso y número de puntos, en bohr)."""
    o = ",".join(f"{v / BOHR:.6f}" for v in origin_A); st = ",".join(f"{v / BOHR:.6f}" for v in step_A)
    wd = Path(wfx).parent
    (wd / "density.cub").unlink(missing_ok=True)
    inp = f"5\n1\n5\n{o}\n{st}\n{n[0]},{n[1]},{n[2]}\n2\n0\nq\n"
    subprocess.run([str(ROOT / "scripts/multiwfn_run.sh"), str(wfx)], input=inp, text=True, capture_output=True,
                   env={**__import__("os").environ, "OMP_NUM_THREADS": "4", "MULTIWFN_TIMEOUT": "3600"})
    shutil.move(wd / "density.cub", out_cube)
    return read_cube(out_cube)


def kabsch(a, b):
    ca, cb = a.mean(0), b.mean(0)
    U, _, Vt = np.linalg.svd((a - ca).T @ (b - cb))
    return U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt, ca, cb


def prueba():
    from ppafm import io as pio
    g, face = "H", "abajo"
    wd = OUT / "prueba" / g / face; wd.mkdir(parents=True, exist_ok=True)
    # malla de ppafm: la de las simulaciones v3 de esta variante (mismo params.ini y caja)
    shutil.copy(V3 / g / f"{face}_desajuste" / "params.ini", wd / "params.ini")
    s, xd = sim.read_xyz(ROOT / "sims/paquete3/orca" / g / "opt.xyz")
    _, yv = sim.read_xyz(V3 / g / f"geometria_{face}.xyz")
    R, ca, cb = kabsch(xd, yv)
    y = (xd - ca) @ R + cb
    lo = np.load(V3 / "H" / face / "df_A1.25.npz")["lo"]
    sim.write_xyz(wd / "mol.xyz", s, y - np.array([lo[0], lo[1], 0.0]))
    subprocess.run(["ppafm-generate-ljff", "-i", "mol.xyz"], cwd=wd, capture_output=True, check=True)
    F, lvec, _, head = pio.loadXSFData(str(wd / "FFLJ_z.xsf"))
    n = np.array(F.shape); step = np.array([lvec[1][0], lvec[2][1], lvec[3][2]]) / n; org = np.array(lvec[0])
    # (a) muestra: densidad en el marco DFT (paso 0,15 Å, molécula ± 6 Å) e interpolación a la malla de ppafm
    o = xd.min(0) - 6.0; nn = np.ceil((xd.max(0) + 6.0 - o) / 0.15).astype(int) + 1
    c = multiwfn_density(ROOT / "sims/paquete3/orca" / g / "sp.wfx", o, [0.15] * 3, nn, wd / "rho_muestra_dft.cub")
    it = RegularGridInterpolator(c.axes_A(), c.data / BOHR ** 3, bounds_error=False, fill_value=0.0)
    gx = [org[i] + np.arange(n[i]) * step[i] for i in range(3)]
    Gs = np.stack(np.meshgrid(*gx, indexing="ij"), -1).reshape(-1, 3) + np.array([lo[0], lo[1], 0.0])
    rho_s = it((Gs - cb) @ R.T + ca).reshape(tuple(n))
    pio.saveXSFData(str(wd / "rho_muestra.xsf"), rho_s, lvec, head=head)
    # (b) punta: CO con el O en el origen; densidad en ± 3 Å con el paso de la malla de ppafm, envuelta periódicamente
    m = np.ceil(3.0 / step).astype(int)
    ct = multiwfn_density(OUT / "co_punta" / "sp.wfx", -m * step, step, 2 * m + 1, wd / "rho_co.cub")
    rho_t = np.zeros(tuple(n))
    sub = ct.data / BOHR ** 3
    ix = [(np.arange(-m[i], m[i] + 1)) % n[i] for i in range(3)]
    rho_t[np.ix_(*ix)] += sub
    pio.saveXSFData(str(wd / "rho_punta.xsf"), rho_t, lvec, head=head)
    print("electrones: muestra", float(rho_s.sum() * np.prod(step)), "punta", float(rho_t.sum() * np.prod(step)), flush=True)
    # (c) energía de Pauli
    r = subprocess.run(["ppafm-conv-rho", "-s", "rho_muestra.xsf", "-t", "rho_punta.xsf", "-B", str(B_PAULI), "-E",
                        "--density_cutoff", str(CUTOFF)], cwd=wd, capture_output=True, text=True)
    (wd / "conv_rho.log").write_text(r.stdout + r.stderr)
    E, le, _, _ = pio.loadXSFData(str(wd / "Epauli.xsf")) if (wd / "Epauli.xsf").exists() else (None, None, None, None)
    if E is None:
        print("sin pauli.xsf; ficheros:", sorted(p.name for p in wd.iterdir())); return
    k = int(round((3.0 - org[2]) / step[2]))
    plano = E[:, :, k] * A_PAULI
    heavy = np.array([e != "H" for e in s])
    pos = (y - np.array([lo[0], lo[1], 0.0]))[:, :2]
    # máximos locales de la energía de Pauli en el plano a 3 Å frente a posiciones atómicas (criterio del paso 1)
    from scipy import ndimage as ndi
    mx = (plano == ndi.maximum_filter(plano, size=9)) & (plano > np.percentile(plano, 99))
    pts = np.argwhere(mx) * step[:2]
    d = [float(np.min(np.linalg.norm(pos - p, axis=1))) for p in pts]
    print("máximos de Pauli a 3 Å:", len(pts), "· distancia al átomo más cercano: mediana", round(float(np.median(d)), 3),
          "máx", round(float(np.max(d)), 3), "Å · rango E", float(plano.min()), float(plano.max()), flush=True)


if __name__ == "__main__" and sys.argv[1] == "prueba":
    prueba()


# ---------------------------------------------------------------------------------------------------------------
# Pasos (2) y (3). Convención comprobada en el paso (1): máximos de Pauli a 0,14 Å (mediana) de los átomos y
# desplazamiento nulo frente a la repulsión LJ por correlación cruzada (r = 0,92). ppafm aplica A dos veces si se
# usa el valor por defecto: `conv-rho` multiplica por su -A (por defecto 18) y `relaxed-scan --noLJ` vuelve a
# multiplicar por Apauli (HighLevel.py, l. 146). Aquí: conv-rho con -A 1 y relaxed-scan con -A 12 explícito.
GROUPS = ["H", "NH2", "OH", "SH"]
COMBOS = [(0.5, 0.0), (0.5, -0.1), (0.25, 0.0), (0.25, -0.1)]
C2 = ROOT / "sims/paquete3/elec_dft"


def run(cmd, wd, log):
    with open(wd / log, "w") as fh:
        subprocess.run(cmd, cwd=wd, stdout=fh, stderr=subprocess.STDOUT, check=True,
                       env={**__import__("os").environ, "OMP_NUM_THREADS": "2"})


def densidades(wd, wfx, xd, T, lo, lvec, head, n, step, org):
    """Muestra (interpolada desde una malla DFT de 0,15 Å) y punta CO (O en el origen, envuelta) en la malla de ppafm."""
    from ppafm import io as pio
    o = xd.min(0) - 6.0; nn = np.ceil((xd.max(0) + 6.0 - o) / 0.15).astype(int) + 1
    c = multiwfn_density(wfx, o, [0.15] * 3, nn, wd / "rho_muestra_dft.cub")
    it = RegularGridInterpolator(c.axes_A(), c.data / BOHR ** 3, bounds_error=False, fill_value=0.0)
    gx = [org[i] + np.arange(n[i]) * step[i] for i in range(3)]
    Gs = np.stack(np.meshgrid(*gx, indexing="ij"), -1).reshape(-1, 3) + np.array([lo[0], lo[1], 0.0])
    pio.saveXSFData(str(wd / "rho_muestra.xsf"), it(T(Gs)).reshape(tuple(n)), lvec, head=head)
    m = np.ceil(3.0 / step).astype(int)
    ct = multiwfn_density(OUT / "co_punta" / "sp.wfx", -m * step, step, 2 * m + 1, wd / "rho_co.cub")
    rho_t = np.zeros(tuple(n))
    rho_t[np.ix_(*[(np.arange(-m[i], m[i] + 1)) % n[i] for i in range(3)])] += ct.data / BOHR ** 3
    pio.saveXSFData(str(wd / "rho_punta.xsf"), rho_t, lvec, head=head)
    for f in ("rho_muestra_dft.cub", "rho_co.cub"):
        (wd / f).unlink(missing_ok=True)


def fdbm_fields(wd):
    """v2 (revisión de código, 17-12): las fuerzas de Pauli que ppafm deriva por FFT oscilan de signo vóxel a vóxel
    (anillado por los picos nucleares de la densidad de todos los electrones; comprobado en TOAT/arriba). Se toma la
    energía (conv-rho -E, A = 1) y las fuerzas se calculan como −∇E por diferencias centradas."""
    from ppafm import io as pio
    run(["ppafm-conv-rho", "-s", "rho_muestra.xsf", "-t", "rho_punta.xsf", "-E", "-A", "1.0", "-B", str(B_PAULI),
         "--density_cutoff", str(CUTOFF)], wd, "conv_rho.log")
    E, lvec, _, head = pio.loadXSFData(str(wd / "Epauli.xsf"))
    step = np.array([lvec[1][0], lvec[2][1], lvec[3][2]]) / np.array(E.shape)
    gx, gy, gz = np.gradient(E, *step)
    for c, gcomp in zip("xyz", (gx, gy, gz)):
        pio.saveXSFData(str(wd / f"FFpauli_{c}.xsf"), -gcomp, lvec, head=head)
    run(["ppafm-generate-dftd3", "-i", "mol.xyz"], wd, "dftd3.log")
    for f in ("rho_muestra.xsf", "rho_punta.xsf"):
        (wd / f).unlink(missing_ok=True)


def scan(wd, combos, amps):
    from ppafm import io as pio
    for k, q in combos:
        run(["ppafm-relaxed-scan", "--noLJ", "-A", str(A_PAULI), "-k", str(k), "-q", str(q)], wd, f"scan_k{k}_q{q}.log")   # -A explícito: el valor por defecto del CLI (1,0) anula el de params.ini
        run(["ppafm-plot-results", "-k", str(k), "-q", str(q), "--arange", str(min(amps)), str(max(amps)), str(len(amps)),
             "--df", "--save_df"], wd, f"plot_k{k}_q{q}.log")
        for a in amps:
            Fd, lv, _, _ = pio.loadXSFData(str(wd / f"Q{q:.2f}K{k:.2f}" / f"Amp{a:.2f}" / "df.xsf"))
            df = np.transpose(Fd, (2, 1, 0))
            z = lv[0][2] + np.arange(df.shape[0]) * cfg["ppafm"]["paso_z_A"]
            np.savez_compressed(wd / f"df_k{k}_q{q}_A{a:.2f}.npz", df=df, z=z)
        shutil.rmtree(wd / f"Q{q:.2f}K{k:.2f}", ignore_errors=True)


def simular_m4():
    """(3) M4: Pauli FDBM + vdW D3 + la electrostática de C2 (potencial DFT con punta dz²), misma malla y marco que C2."""
    from ppafm import io as pio
    for g in GROUPS:
        s, xd = sim.read_xyz(ROOT / "sims/paquete3/orca" / g / "opt.xyz")
        for face in cfg["registro"]["caras"]:
            wd = OUT / "fdbm_M4" / g / face; wd.mkdir(parents=True, exist_ok=True)
            if all((wd / f"df_k{k}_q{q}_A{a:.2f}.npz").exists() for k, q in COMBOS for a in cfg["ppafm"]["amplitudes_A"]):
                continue
            src = C2 / g / face
            for f in ("params.ini", "mol.xyz", "FFel_x.xsf", "FFel_y.xsf", "FFel_z.xsf"):
                shutil.copy(src / f, wd / f)
            _, yv = sim.read_xyz(V3 / g / f"geometria_{face}.xyz")
            R, ca, cb = kabsch(xd, yv)
            T = lambda P: (P - cb) @ R.T + ca  # noqa: E731
            lo = np.load(V3 / "H" / face / "df_A1.25.npz")["lo"]
            F, lvec, _, head = pio.loadXSFData(str(src / "FFLJ_z.xsf"))
            n = np.array(F.shape); step = np.array([lvec[1][0], lvec[2][1], lvec[3][2]]) / n
            densidades(wd, ROOT / "sims/paquete3/orca" / g / "sp.wfx", xd, T, lo, lvec, head, n, step, np.array(lvec[0]))
            fdbm_fields(wd)
            scan(wd, COMBOS, cfg["ppafm"]["amplitudes_A"])
            print("M4", g, face, "FDBM hecho", flush=True)


def simular_conocidas():
    """(2) H2Pc y TOAT: LJ frente a FDBM (sin electrostática en los dos), en el marco y la caja de p12."""
    from ppafm import io as pio
    SIMS = ROOT / cfg["conocidas_registro"]["salida"]
    for mol in ("TOAT", "H2Pc"):
        s, xd = sim.read_xyz(ROOT / "sims/paquete4/orca" / mol / "opt.xyz")
        for face in cfg["registro"]["caras"]:
            wd = OUT / "fdbm_conocidas" / mol / face; wd.mkdir(parents=True, exist_ok=True)
            if (wd / "df_k0.5_q0.0_A0.50.npz").exists():
                continue
            sg, yv = sim.read_xyz(SIMS / mol / f"geometria_{face}.xyz")
            assert sg == s
            shutil.copy(SIMS / mol / face / "params.ini", wd / "params.ini")
            lo = yv[:, :2].min(0) - cfg["ppafm"]["margen_A"]
            R, ca, cb = kabsch(xd, yv)
            y = (xd - ca) @ R + cb
            sim.write_xyz(wd / "mol.xyz", s, y - np.array([lo[0], lo[1], 0.0]))
            run(["ppafm-generate-ljff", "-i", "mol.xyz"], wd, "ljff.log")
            F, lvec, _, head = pio.loadXSFData(str(wd / "FFLJ_z.xsf"))
            n = np.array(F.shape); step = np.array([lvec[1][0], lvec[2][1], lvec[3][2]]) / n
            T = lambda P: (P - cb) @ R.T + ca  # noqa: E731
            densidades(wd, ROOT / "sims/paquete4/orca" / mol / "sp.wfx", xd, T, lo, lvec, head, n, step, np.array(lvec[0]))
            fdbm_fields(wd)
            scan(wd, [(0.5, 0.0)], cfg["ppafm"]["amplitudes_A"])
            print(mol, face, "FDBM hecho", flush=True)


def validar_conocidas():
    """(2) Criterio: el FDBM se usa en M4 solo si su ZNCC local (LoG + máscara, mismo registro restringido alrededor
    de la pose de p12) supera a la del LJ en H2Pc y en TOAT."""
    import pandas as pd
    from afmstruct.score import log_stack, register
    SIMS = ROOT / cfg["conocidas_registro"]["salida"]
    reg = pd.read_csv(ROOT / cfg["conocidas_registro"]["tabla"]).sort_values("zncc_local", ascending=False)
    sig = cfg["metrica_local"]["log_sigma_A"] / cfg["ppafm"]["paso_xy_A"]
    rows = []
    for mol in ("TOAT", "H2Pc"):
        e = np.load(SIMS / mol / "experimento_remuestreado.npz")
        elog = log_stack(e["df"], sig)
        for face in cfg["registro"]["caras"]:
            for a in cfg["ppafm"]["amplitudes_A"]:
                b = reg[(reg.molecula == mol) & (reg.cara == face) & (reg.amplitud_A == a)].iloc[0]
                angs = np.arange(b.angulo - 4, b.angulo + 4.1, 1.0)
                for modelo, f in (("LJ", SIMS / mol / face / f"df_A{a:.2f}.npz"),
                                  ("FDBM", OUT / "fdbm_conocidas" / mol / face / f"df_k0.5_q0.0_A{a:.2f}.npz")):
                    d = np.load(f)
                    r = register(elog, e["z"], log_stack(d["df"], sig), d["z"], angs, mirrors=(bool(b.espejo),), mask=e["mask"], z0_step=1)
                    rows.append({"molecula": mol, "cara": face, "amplitud_A": a, "modelo": modelo, "zncc_local": r.score})
            print(mol, face, "validado", flush=True)
    t = pd.DataFrame(rows)
    t.to_csv(ROOT / "results/tables/p20_validacion_conocidas.csv", index=False, float_format="%.4g")
    print(t.pivot_table(index=["molecula", "cara", "amplitud_A"], columns="modelo", values="zncc_local").round(4).to_string())


def analizar_m4():
    spec = __import__("importlib.util").util.spec_from_file_location("p18", ROOT / "scripts/p18_elec_dft_analisis.py")
    p18 = __import__("importlib.util").util.module_from_spec(spec); spec.loader.exec_module(p18)
    p18.OUT, p18.TAB = OUT / "fdbm_M4", "p20_fdbm"
    p18.separacion(); p18.sitio_real()


if __name__ == "__main__" and sys.argv[1] in ("simular_m4", "simular_conocidas", "validar_conocidas", "analizar_m4"):
    globals()[sys.argv[1]]()
