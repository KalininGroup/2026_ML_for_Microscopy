"""Relax the end states of the DFT-MD validation kicks (dft_out/dft_si_nb_p_t*_ot_*_pos.xyz, last frame) with the
fine-tuned v1 model and count the bonds of the kicked C and of the Si: which basin did the kick end in? The 120 fs
label of dft_threshold.py is unreliable for tilted kicks (stretched bonds still recovering).
Usage (from a folder with the _pos.xyz files and mh3_ft.model): python dft_val_quench.py"""
import glob, os, sys, numpy as np, warnings; warnings.filterwarnings("ignore")
from ase.io import read
from ase.optimize import FIRE
from mace.calculators import MACECalculator
F = os.path.dirname(os.path.abspath(__file__))
base = read(f"{F}/models/Si_sub3.extxyz"); sym = np.array(base.get_chemical_symbols())
si = int(np.where(sym == "Si")[0][0]); d = base.get_distances(si, range(len(base)), mic=True); d[si] = 9; k = int(np.argmin(d))
calc = MACECalculator(model_paths="mh3_ft.model", default_dtype="float32", device="cpu")
def bonds(a, i, rc):
    r = a.get_distances(i, [j for j in range(len(a)) if j != i], mic=True); return int((r < rc).sum())
for f in sorted(glob.glob("dft_*_pos.xyz")):
    a = read(f, -1); a.cell = base.cell; a.pbc = True
    pre = (bonds(a, k, 2.0), bonds(a, si, 2.2))
    a.calc = calc; FIRE(a, logfile=None).run(fmax=0.05, steps=800)
    zc = np.median(a.positions[:, 2])
    dk = np.linalg.norm((a.positions[k] - base.positions[k])[:2])
    print(f"{f[:-8]:34s} end of MD: C bonds {pre[0]}, Si bonds {pre[1]} | quenched (v1 MACE): C bonds {bonds(a, k, 2.0)}, "
          f"Si bonds {bonds(a, si, 2.2)}, C dxy {dk:.2f} Å, C dz {a.positions[k, 2] - zc:+.2f}, Si dz {a.positions[si, 2] - zc:+.2f}", flush=True)
print("start: C bonds", bonds(base, k, 2.0), "Si bonds", bonds(base, si, 2.2), "Si dz %+.2f" % (base.positions[si, 2] - np.median(base.positions[:, 2])))
