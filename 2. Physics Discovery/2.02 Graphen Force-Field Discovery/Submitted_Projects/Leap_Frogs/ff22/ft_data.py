"""Training data for fine-tuning MACE-MP-0 medium on DFT (PBE, CP2K): the regime of the kick tests, where MACE is soft.
  ft_data.py select [--dft-out dft_out] [--hold-out dft_si_nb_p_]  -> ft/frames.extxyz (structures to recompute)
  ft_data.py collect                                                -> ft/train.extxyz, ft/test.extxyz, ft/e0s.txt
  ft_data.py select_v2                                              -> ft/frames_v2.extxyz (v1-model kick trajectories)
  FRAMES=frames.extxyz,frames_v2.extxyz SUF=_v2 ft_data.py collect  -> ft/train_v2.extxyz, ft/test_v2.extxyz, ft/e0s_v2.txt
select: frames from the DFT-MD kick trajectories (CP2K, SCF=ot, 1 frame per fs): every 2 fs in the first 30 fs (the
collision, bonds stretched and broken) and every 8 fs after that, plus thermal frames from MACE Langevin MD at 300 K and
1200 K (normal graphene, so the model does not forget it). Trajectories whose name starts with the hold-out prefix
(default: C next to Si kicked toward the Si side, +z) go to the test set only: that case validates the fine-tuned model.
collect: reads the single points of dft_singlepoint.py (ft/sp/*.extxyz) into REF_energy / REF_forces and writes the
E0s for mace_run_train: MACE-MP-0 E0s shifted to the CP2K energy zero by a least-squares fit per element.
Env: DEVICE (cpu|cuda, thermal MD and E0s), NTHERM (thermal frames per structure and temperature, default 10)."""
import os, sys, glob, argparse, numpy as np
from ase.io import read, write
from ase import units

HERE = os.path.dirname(os.path.abspath(__file__))
FT = os.path.join(HERE, "ft")
DEVICE = os.environ.get("DEVICE", "cpu")
BASES = {"pristine": "models/pristine.extxyz", "si_nb": "models/Si_sub3.extxyz"}


def mace(model="medium", dtype="float64"):
    import torch
    if not hasattr(torch.compiler, "is_compiling"):
        torch.compiler.is_compiling = torch._dynamo.is_compiling
    from mace.calculators import mace_mp
    return mace_mp(model=model, default_dtype=dtype, device=DEVICE)


def select(args):
    os.makedirs(FT, exist_ok=True)
    out = []
    files = sorted(glob.glob(os.path.join(args.dft_out, "dft_*_ot_*_pos.xyz")))
    for f in files:
        name = os.path.basename(f)[:-len("_pos.xyz")]
        if "_uks" in name or os.path.getsize(f) == 0:  # spin-unrestricted timing tests / empty output
            print("spin test or empty, skipped:", name); continue
        held = name.startswith(args.hold_out)
        case = "pristine" if name.startswith("dft_pristine") else "si_nb"
        base = read(os.path.join(HERE, BASES[case]))
        fr = read(f, ":")
        if len(fr) < 100:  # 20-step timing tests
            print("short trajectory, skipped:", name, len(fr)); continue
        t = np.arange(len(fr)) * 1.0  # fs (every 4 MD steps of 0.25 fs)
        keep = [i for i in range(len(fr)) if (t[i] <= 30 and i % 2 == 0) or (t[i] > 30 and i % 8 == 0)]
        for i in keep:
            a = fr[i]; a.cell = base.cell; a.pbc = True; a.info = dict(src=name, t_fs=float(t[i]), kind="holdout" if held else "kick")
            out.append(a)
        print(f"{name}: {len(keep)} of {len(fr)} frames" + (" (hold-out: test set only)" if held else ""))
    n_kick = len(out)
    if args.ntherm > 0:
        from ase.md.langevin import Langevin
        from ase.md.velocitydistribution import MaxwellBoltzmannDistribution
        calc = mace(dtype="float32")  # float64 is ~30x slower on the GTX 1080 Ti
        for case, p in BASES.items():
            for T in (300, 1200):
                a = read(os.path.join(HERE, p)); a.calc = calc
                rng = np.random.default_rng(T + len(a))
                MaxwellBoltzmannDistribution(a, temperature_K=T, rng=rng)
                md = Langevin(a, 1.0 * units.fs, temperature_K=T, friction=0.02, rng=rng)
                md.run(500)  # 0.5 ps to equilibrate
                for j in range(args.ntherm):
                    md.run(100)
                    b = a.copy(); b.calc = None; b.info = dict(src=f"mace_langevin_{case}_{T}K", t_fs=600.0 + 100 * j, kind="thermal")
                    out.append(b)
                print(f"thermal {case} {T} K: {args.ntherm} frames")
    for i, a in enumerate(out): a.info["fid"] = i
    write(os.path.join(FT, "frames.extxyz"), out)
    print(f"ft/frames.extxyz: {len(out)} frames ({n_kick} kick, {len(out) - n_kick} thermal)")


V2_HOLD = ("traj_ft_si_nb_p_", "traj_ft_si_nb_p_t30_f90_", "traj_ft_si_nb_p_t10_f180_")  # whole directions kept for testing


def select_v2(args):
    """Active-learning frames for fine-tune v2: kick trajectories of the v1 model (md_threshold.py TRAJ=1, CALC=mace_ft;
    curta/tasks_v2traj.txt: every Si-site direction just below and just above its v1 threshold, pristine at 22.5 / 24.5 eV).
    Frames every 3 fs up to 30 fs (bonds stretch and break) and every 15 fs after. Directions in V2_HOLD (straight +z,
    and the two tilted +z directions of the DFT-MD validation kicks) go to the test set only. -> ft/frames_v2.extxyz"""
    out = []
    for f in sorted(glob.glob(os.path.join(HERE, "traj_ft_*.traj"))):
        name = os.path.basename(f)[:-len(".traj")]
        held = any(name.startswith(h) and (h != "traj_ft_si_nb_p_" or name[len(h):][0].isdigit()) for h in V2_HOLD)
        case = "pristine" if "_pristine_" in name else "si_nb"
        base = read(os.path.join(HERE, BASES[case])); fr = read(f, ":")
        keep = [i for i in range(len(fr)) if (0 < i <= 30 and i % 3 == 0) or (i > 30 and i % 15 == 0)]
        for i in keep:
            a = fr[i].copy(); a.calc = None; a.cell = base.cell; a.pbc = True
            a.info = dict(src=name, t_fs=float(i), kind="holdout" if held else "kick")
            out.append(a)
        print(f"{name}: {len(keep)} frames" + (" (hold-out)" if held else ""))
    for i, a in enumerate(out): a.info["fid"] = i
    write(os.path.join(FT, "frames_v2.extxyz"), out)
    print(f"ft/frames_v2.extxyz: {len(out)} frames, {sum(a.info['kind'] == 'holdout' for a in out)} hold-out")


def collect(args):
    from ase.calculators.singlepoint import SinglePointCalculator
    fr = [a for fn in os.environ.get("FRAMES", "frames.extxyz").split(",") for a in read(os.path.join(FT, fn), ":")]
    SUF = os.environ.get("SUF", "")  # e.g. _v2: writes train_v2 / test_v2 / e0s_v2
    done, bad = [], []
    for a in fr:
        f = os.path.join(FT, "sp", f"{a.info['src']}_{a.info['t_fs']:g}.extxyz")
        if not os.path.exists(f): bad.append(a.info["fid"]); continue
        b = read(f)
        if not b.info.get("converged", False): bad.append(a.info["fid"]); continue
        b.info["REF_energy"] = b.info["dft_energy"]; b.arrays["REF_forces"] = b.arrays["dft_forces"]
        done.append(b)
    print(f"{len(done)} of {len(fr)} single points usable; missing or not converged: {bad}")
    calc = mace()
    model = calc.models[0]
    e0 = dict(zip([int(z) for z in model.atomic_numbers], model.atomic_energies_fn.atomic_energies.detach().cpu().numpy().ravel()))
    els = sorted({int(z) for a in done for z in a.numbers})
    X = np.array([[np.sum(a.numbers == z) for z in els] for a in done], float)
    y = []
    for a in done:
        b = a.copy(); b.calc = calc; y.append(a.info["REF_energy"] - b.get_potential_energy())
    y = np.array(y)
    d, *_ = np.linalg.lstsq(X, y, rcond=None)
    res = y - X @ d
    e0s = {z: float(e0[z] + dz) for z, dz in zip(els, d)}
    open(os.path.join(FT, f"e0s{SUF}.txt"), "w").write(repr(e0s) + "\n")
    print("E0s", e0s, f"| MACE-MP-0 vs DFT after the shift: energy RMS {np.sqrt(np.mean(res ** 2)):.3f} eV per frame")
    fm = np.concatenate([a.arrays["REF_forces"] for a in done])
    fp = []
    for a in done:
        b = a.copy(); b.calc = calc; fp.append(b.get_forces())
    print(f"force RMS error of MACE-MP-0 (before fine-tuning): {np.sqrt(np.mean((np.concatenate(fp) - fm) ** 2)):.3f} eV/A")
    for a in done:
        for k in ("dft_energy",): a.info.pop(k, None)
        a.arrays.pop("dft_forces", None)
    test = [a for a in done if a.info.get("kind") == "holdout"]; train = [a for a in done if a.info.get("kind") != "holdout"]
    write(os.path.join(FT, f"train{SUF}.extxyz"), train)
    if test: write(os.path.join(FT, f"test{SUF}.extxyz"), test)
    print(f"ft/train{SUF}.extxyz: {len(train)} frames; ft/test{SUF}.extxyz (hold-out): {len(test)} frames")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["select", "select_v2", "collect"])
    ap.add_argument("--dft-out", default=os.path.join(HERE, "dft_out"))
    ap.add_argument("--hold-out", default="dft_si_nb_p_")
    ap.add_argument("--ntherm", type=int, default=int(os.environ.get("NTHERM", 10)))
    a = ap.parse_args()
    {"select": select, "select_v2": select_v2, "collect": collect}[a.mode](a)
