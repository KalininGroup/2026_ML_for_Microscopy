"""Spectra of the projected potential of all amorphous film materials of the 17 specimens (offline, no specimen seed): hk_film.npz"""
import sys
from pathlib import Path
import numpy as np
from mlm3 import hrtem_desc as hd
from tem_twin3.multiscale import components as C
from tem_twin3.multiscale.wave import reference_spectrum
S = {}
for c in hd.test_set(2026):
    tem = hd._tem_for(hd.frame_description(c[0], c[1], c[2], specimen_seed=c[3], defocus_nm=c[4]))
    for q in tem.specimen.components:
        if isinstance(q, C.AmorphousLayer): print("%-24s %-34s t0 %.1f nm" % (c[0], q.mat.name, q.t0)); S[q.mat.name] = np.array(reference_spectrum(q.mat), np.float32)
np.savez(Path(__file__).resolve().parents[1] / "hk_film.npz", **S); print(len(S), "materials")
