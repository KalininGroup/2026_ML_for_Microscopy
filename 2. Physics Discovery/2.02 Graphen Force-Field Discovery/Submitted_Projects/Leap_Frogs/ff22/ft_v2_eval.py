"""Held-out test of fine-tune v1 vs v2 against DFT (ft/test_v2.extxyz: whole kick directions never trained on, plus the
straight +z DFT-MD trajectories). Per source group: energy along the trajectory relative to its first frame (rms, eV)
and force RMSE on active atoms (|F_DFT| > 1 eV/Å) and on all atoms.
Usage: ft_v2_eval.py <v1.model> <v2.model> [test file]  -> ft_v2_eval.json"""
import sys, json, re, numpy as np, warnings; warnings.filterwarnings("ignore")
from ase.io import read
from mace.calculators import MACECalculator
m1, m2 = sys.argv[1], sys.argv[2]; fn = sys.argv[3] if len(sys.argv) > 3 else "ft/test_v2.extxyz"
fr = read(fn, ":")
grp = lambda a: re.sub(r"_[0-9.]+(eV)?$", "", a.info["src"])
out = {}
for tag, mp in (("v1", m1), ("v2", m2)):
    calc = MACECalculator(model_paths=mp, default_dtype="float64", device="cpu")
    res = {}
    for a in fr:
        b = a.copy(); b.calc = calc; E = b.get_potential_energy(); F = b.get_forces()
        res.setdefault(a.info["src"], []).append((a.info["t_fs"], E, a.info["REF_energy"], F, a.arrays["REF_forces"]))
    groups = {}
    for src, rs in res.items():
        rs.sort(key=lambda r: r[0]); e0m, e0d = rs[0][1], rs[0][2]
        de = [(r[1] - e0m) - (r[2] - e0d) for r in rs]
        Fm = np.concatenate([r[3] for r in rs]); Fd = np.concatenate([r[4] for r in rs]); act = np.linalg.norm(Fd, axis=1) > 1.0
        g = groups.setdefault(re.sub(r"_[0-9.]+(eV)?$", "", src), dict(de=[], fa=[], fall=[]))
        g["de"] += de; g["fa"].append((Fm[act] - Fd[act]).ravel()); g["fall"].append((Fm - Fd).ravel())
    out[tag] = {k: dict(n=len(v["de"]), dE_rms=float(np.sqrt(np.mean(np.square(v["de"])))),
                        F_active_rmse=float(np.sqrt(np.mean(np.square(np.concatenate(v["fa"]))))),
                        F_all_rmse=float(np.sqrt(np.mean(np.square(np.concatenate(v["fall"])))))) for k, v in groups.items()}
print(f"{'held-out group':34s} {'n':>4s}   v1 dE / F act / F all      v2 dE / F act / F all")
for k in out["v1"]:
    a, b = out["v1"][k], out["v2"][k]
    print(f"{k:34s} {a['n']:4d}   {a['dE_rms']:5.2f} / {a['F_active_rmse']:4.2f} / {a['F_all_rmse']:4.2f}      "
          f"{b['dE_rms']:5.2f} / {b['F_active_rmse']:4.2f} / {b['F_all_rmse']:4.2f}")
json.dump(out, open("ft_v2_eval.json", "w"), indent=1)
