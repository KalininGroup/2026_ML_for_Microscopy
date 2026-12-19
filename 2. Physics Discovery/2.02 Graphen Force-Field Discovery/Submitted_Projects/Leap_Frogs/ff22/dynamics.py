"""Beam-driven Si dynamics: per-frame jump probability -> cross-section (dose from Valleti 2021 methods: 20 pA, 33.5 s/frame,
FOV from our FFT calibration) -> displacement threshold via McKinley-Feshbach. Block bootstrap over frames."""
import pickle, numpy as np, json
from scipy.optimize import brentq
from mf import sigma_thermal
from common import PX
D = pickle.load(open("si_disp.pkl", "rb"))
NE = 20e-12 * 33.5 / 1.602177e-19; AREA = (512 * PX) ** 2; DOSE = NE / AREA  # e/Å² per frame
print(f"electrons/frame {NE:.3g}, FOV {512*PX/10:.2f} nm, dose {DOSE:.3g} e/Å² per frame ({DOSE/33.5:.3g} e/Å²/s)")
kB = 8.617e-5; vrms = np.sqrt(kB * 300 * 1.602e-19 / (12.011 * 1.6605e-27))
def Ed_of_sigma(s_b):  # per-C-atom cross-section (barn) -> threshold
    return brentq(lambda e: sigma_thermal(1e5, 6, 12.011, e, vrms) - s_b, 5, 22)
rng = np.random.default_rng(0); out = {}
defs = {"clear jump 1.1-2.9 Å": (1.1, 2.9), "jump or loss >1.1 Å": (1.1, 99), "any move >0.5 Å (upper bound)": (0.5, 99)}
for k in ["3f", "edge", "4f+"]:
    a = np.array(D[k]); t = a[:, 0].astype(int); d = a[:, 1]; blocks = np.unique(t // 5)
    for name, (lo, hi) in defs.items():
        def stat(idx):
            p = np.mean((d[idx] > lo) & (d[idx] <= hi)); return p
        p0 = stat(np.arange(len(d))); bs = []
        for _ in range(1000):
            bsel = rng.choice(blocks, len(blocks)); idx = np.concatenate([np.where(t // 5 == b)[0] for b in bsel]); bs.append(stat(idx))
        plo, phi = np.percentile(bs, [16, 84])
        sig = lambda p: -np.log(1 - p) / DOSE / 1e-8  # barn per Si
        res = dict(n=len(d), p=p0, p68=[plo, phi], sigma_si_b=sig(p0), sigma_si_68=[sig(plo), sig(phi)])
        if k == "3f":  # Susi mechanism: knock-on of one of 3 C neighbours
            res["Ed_C_neighbour_eV"] = Ed_of_sigma(sig(p0) / 3); res["Ed_68"] = [Ed_of_sigma(sig(phi) / 3), Ed_of_sigma(sig(plo) / 3)]
        out[f"{k}: {name}"] = res
        print(f"{k:4s} {name:32s} n={len(d)} p={p0:.3f} ({plo:.3f}-{phi:.3f})  sigma/Si={res['sigma_si_b']:.1f} b"
              + (f"  -> E_d(C neighbour) = {res['Ed_C_neighbour_eV']:.1f} ({res['Ed_68'][0]:.1f}-{res['Ed_68'][1]:.1f}) eV" if k == "3f" else ""))
json.dump(dict(dose_e_per_A2_frame=DOSE, results=out), open("dynamics.json", "w"), indent=1)
