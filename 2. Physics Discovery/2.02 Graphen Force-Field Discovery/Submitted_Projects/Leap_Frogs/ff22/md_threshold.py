"""Displacement threshold by MACE MD: give one atom a kick along ±z (beam direction) with kinetic energy E, run NVE,
classify the outcome. Bisection in E. Usage: md_threshold.py <case> <dir +1/-1> [Elo Ehi]
cases: pristine (any C), si_nb (C neighbour of 3-fold Si in Si_sub3; the Si bulges to +z), si4_nb (C neighbour of the
flat 4-fold Si in Si_DV4; Si counts as moved if it leaves the plane by > 0.8 Å).
Angle-resolved kicks: THETA (deg, polar angle from the ±z axis) and PHI (deg, azimuth; 0 = in-plane direction from the
kicked C to the Si for si_nb, to one C neighbour for pristine; 180 = away from it). For THETA > 0 the upper bracket Ehi
is tested first: if nothing happens there the direction is inactive (choose Ehi = E_max cos^2(THETA) + thermal margin).
SNAP=<i> starts from snapshot i of a SNAPT (300 K) Langevin run, positions only (threshold spread); RES = bisection
resolution in eV (default 0.5). QUENCH=1 minimises (FIRE) the structure after the MD and classifies the relaxed basin instead of the last MD frame
(a near-threshold run can be caught mid-motion at TFS). Output names get _q / _T<TFS> suffixes for non-default settings."""
import sys, json, time, numpy as np
from ase.io import read
from ase.md.verlet import VelocityVerlet
from ase import units
case, sgn = sys.argv[1], int(sys.argv[2]); Elo, Ehi = (float(sys.argv[3]), float(sys.argv[4])) if len(sys.argv) > 4 else (10.0, 24.0)
TFS, DT = (float(__import__("os").environ.get("TFS", 120.0)), 0.25)
DEVICE = __import__("os").environ.get("DEVICE", "cpu")  # "cuda" on a GPU (Colab/Modal)
THETA, PHI = (float(__import__("os").environ.get(k, 0.0)) for k in ("THETA", "PHI"))
QUENCH = __import__("os").environ.get("QUENCH", "0") == "1"
CALC = __import__("os").environ.get("CALC", "mace")  # mace | mace_ft | gfn1 | gfn2 (xTB via tblite; periodic, slower)
# mace_ft: a MACE model fine-tuned on DFT (ft_data.py, curta/ft_train.sbatch); MACE_MODEL = path of the .model file
if CALC in ("mace", "mace_ft"):
    import torch
    if not hasattr(torch.compiler, "is_compiling"):  # mace-torch 0.3.16 expects torch >= 2.3; Curta CUDA module: 2.1.2
        torch.compiler.is_compiling = torch._dynamo.is_compiling
    from mace.calculators import mace_mp
    if CALC == "mace":
        calc = mace_mp(model="medium", default_dtype="float32", device=DEVICE)
    else:
        from mace.calculators import MACECalculator
        calc = MACECalculator(model_paths=__import__("os").environ["MACE_MODEL"], default_dtype="float32", device=DEVICE)
else:
    from tblite.ase import TBLite
    calc = TBLite(method={"gfn1": "GFN1-xTB", "gfn2": "GFN2-xTB"}[CALC], electronic_temperature=float(__import__("os").environ.get("ETEMP", 500)), verbosity=0)
MSUF = "_" + CALC if CALC.startswith("gfn") else ""  # xTB runs start from structures relaxed with that method (cell too)
base = read(f"models/pristine{MSUF}.extxyz" if case == "pristine" else ("models/Si_DV4.extxyz" if case == "si4_nb" else f"models/Si_sub3{MSUF}.extxyz"))
if CALC == "mace_ft":  # relax positions with the fine-tuned model (cell kept), so the kick starts from its minimum
    from ase.optimize import FIRE
    base.calc = calc; FIRE(base, logfile=None).run(fmax=0.01, steps=500); base.calc = None
sym = np.array(base.get_chemical_symbols())
if case == "pristine":
    k = int(np.argmin(np.linalg.norm(base.positions[:, :2] - base.cell.diagonal()[:2] / 2, axis=1))); si = None
else:
    si = int(np.where(sym == "Si")[0][0]); d = base.get_distances(si, range(len(base)), mic=True); d[si] = 9
    k = int(np.argmin(d))
ref = base.get_distance(k, si if si is not None else int(np.argsort(base.get_distances(k, range(len(base)), mic=True))[1]),
                        mic=True, vector=True)
e1 = np.r_[ref[:2], 0] / np.hypot(*ref[:2]); e2 = np.cross([0, 0, 1], e1)
th, ph = np.radians(THETA), np.radians(PHI)
NHAT = np.sin(th) * (np.cos(ph) * e1 + np.sin(ph) * e2) + np.r_[0, 0, sgn * np.cos(th)]  # unit kick direction
# FTTAG (default ft_) prefixes the fine-tuned model's outputs, e.g. FTTAG=ft2_ for fine-tune v2
TAG = {"mace": "", "mace_ft": __import__("os").environ.get("FTTAG", "ft_")}.get(CALC, CALC + "_") + f"{case}_{'p' if sgn > 0 else 'm'}" + (f"_t{THETA:g}_f{PHI:g}" if THETA > 0 else "") \
    + (f"_T{TFS:g}" if TFS != 120.0 else "") + ("_q" if QUENCH else "") \
    + (f"_eT{float(__import__('os').environ.get('ETEMP', 500)):g}" if CALC.startswith("gfn") and float(__import__("os").environ.get("ETEMP", 500)) != 500 else "")
Z0SI = None if si is None else np.sign(base.positions[si, 2] - np.median(base.positions[:, 2]))
if si is not None and abs(base.positions[si, 2] - np.median(base.positions[:, 2])) < 0.3: Z0SI = None  # flat Si (si4_nb): no flip test
SNAP = __import__("os").environ.get("SNAP", "")  # thermal-snapshot start: threshold spread from lattice configurations
if SNAP:  # positions from a SNAPT (default 300 K) Langevin run with this model, own seed per snapshot; velocities stay
    import os  # zero (the kick is given to one atom), so the vibration velocity is not counted twice: MF averaging has it
    from ase.io import write
    from ase.md.langevin import Langevin
    from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
    Ts, isn = float(os.environ.get("SNAPT", 300)), int(SNAP)
    fsn = f"models/snap_{CALC}{('_' + os.environ.get('FTTAG', 'ft_').strip('_')) if CALC == 'mace_ft' else ''}_{case}_{Ts:g}K_{isn}.extxyz"
    if os.path.exists(fsn): sn = read(fsn)
    else:
        sn = base.copy(); sn.calc = calc; rng = np.random.default_rng(1000 + isn)
        MaxwellBoltzmannDistribution(sn, temperature_K=Ts, rng=rng)
        Langevin(sn, 1.0 * units.fs, temperature_K=Ts, friction=0.02, rng=rng).run(800)
        sn.calc = None; sn.set_velocities(np.zeros((len(sn), 3))); write(fsn + f".{os.getpid()}.tmp", sn, format="extxyz"); os.replace(fsn + f".{os.getpid()}.tmp", fsn)
    base.positions = sn.positions.copy(); TAG += f"_s{isn}_T{Ts:g}K"
RES = float(__import__("os").environ.get("RES", 0.5))  # bisection resolution (eV)
def classify(a, p0):
    zc = np.median(a.positions[:, 2]); dk = a.positions[k] - p0[k]
    out = dict(dz_k=float(a.positions[k, 2] - zc), dxy_k=float(np.hypot(*dk[:2])))
    nb = a.get_distances(k, [i for i in range(len(a)) if i != k], mic=True); out["k_nbonds"] = int((nb < 2.0).sum())
    if si is not None:
        ds = a.positions[si] - p0[si]; out["dxy_si"] = float(np.hypot(*ds[:2])); out["dz_si"] = float(a.positions[si, 2] - zc)
        nbs = a.get_distances(si, [i for i in range(len(a)) if i != si], mic=True); out["si_nbonds"] = int((nbs < 2.2).sum())
    sput = abs(out["dz_k"]) > 4.0 and out["k_nbonds"] == 0
    moved = out["dxy_k"] > 0.8 or (si is not None and (out["dxy_si"] > 0.8 or (np.sign(out["dz_si"]) != Z0SI if Z0SI is not None else abs(out["dz_si"]) > 0.8)))
    out["event"] = "sputter" if sput else ("rearranged" if moved else "none")
    return out
def run(E):
    a = base.copy(); a.calc = calc; a.set_velocities(np.zeros((len(a), 3)))
    v = a.get_velocities(); m = a.get_masses()[k]
    v[k] = NHAT * np.sqrt(2 * E / m)  # ASE units: eV, amu, Å -> velocity in Å/(ASE time unit)
    a.set_velocities(v); p0 = a.positions.copy()
    md = VelocityVerlet(a, DT * units.fs)
    if __import__("os").environ.get("TRAJ"):  # TRAJ=1 writes a trajectory for VMD/OVITO (every 1 fs)
        from ase.io import Trajectory
        tr = Trajectory(f"traj_{TAG}_{E:.2f}eV.traj", "w", a); md.attach(tr.write, interval=4)
    md.run(int(TFS / DT))
    out = dict(E=E, **classify(a, p0))
    if QUENCH:  # classify the basin the system relaxes into
        from ase.optimize import FIRE
        a.set_velocities(np.zeros((len(a), 3))); opt = FIRE(a, logfile=None); opt.run(fmax=0.05, steps=600)
        q = classify(a, p0); out["event_md"] = out["event"]; out.update({f"{key}_q": val for key, val in q.items()})
        out["event"] = q["event"]; out["quench_steps"] = opt.nsteps
    return out
if __name__ == "__main__":
    if Elo == Ehi:  # single test
        t = time.time(); r = run(Elo); print(r, "%.0f s" % (time.time() - t))
        json.dump(dict(case=case, dir=sgn, theta=THETA, phi=PHI, tfs=TFS, quench=QUENCH, run=r), open(f"md_one_{TAG}_{Elo:g}.json", "w"), indent=1)
        sys.exit()
    log = []; lo, hi = Elo, Ehi
    if THETA > 0:  # is the direction active at all below Ehi?
        r = run(hi); log.append(r); print(r, flush=True)
        if r["event"] == "none": lo, hi = hi, None
    while hi is not None and hi - lo > RES:
        mid = round((lo + hi) / 2, 2); r = run(mid); log.append(r); print(r, flush=True)
        if r["event"] == "none": lo = mid
        else: hi = mid
    json.dump(dict(case=case, dir=sgn, theta=THETA, phi=PHI, tfs=TFS, quench=QUENCH, threshold=[lo, hi], runs=log),
              open(f"md_thr_{TAG}.json", "w"), indent=1)
    print("threshold between", lo, "and", hi, "eV" if hi is not None else "eV (inactive: nothing at Ehi)")
