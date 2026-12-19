"""Calibrate astigmatism convention on noise-free self-cases: try (cfac, aoff) variants."""
import glob, json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import ctf_fit as F
from ctf_selfscore import CACHE, case_score

T = [t for t in json.load(open(os.path.join(CACHE, "truth_1.json"))) if t["dose"] == "noise-free"][:8]
for cfac in (0.5, 1.0):
    for aoff in (0.0, 90.0):
        F.CFAC, F.AOFF = cfac, aoff
        sc = []
        for t in T:
            # fit defaults are bound at def time; pass via module globals through lambda default
            img = np.load(os.path.join(CACHE, t["file"]))
            lam, Cs = F.wavelength_A(200), 1.2e7
            kx, ky, r = F.whiten(img, t["pixel_A"])
            best = max(((F.ncc(kx[::3], ky[::3], r[::3], (t["defocus_nm"], t["astigmatism_nm"], t["astigmatism_deg"]), lam, Cs, 0.2)), 0) for _ in [0])
            sc.append(best[0])
        print(cfac, aoff, "NCC at truth:", np.round(np.mean(sc), 3), flush=True)
