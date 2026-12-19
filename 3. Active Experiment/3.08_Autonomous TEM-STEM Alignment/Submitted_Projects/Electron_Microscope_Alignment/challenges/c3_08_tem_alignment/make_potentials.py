"""python make_potentials.py FOLDER THICK(A) CASE...   projected potentials of the film that does not repeat (40 nm field), slices of 5 A, from abTEM 1.1. Same random numbers as independent_test.py."""
import os, sys, time
import numpy as np, abtem
import independent_test as I
abtem.config.set({"scheduler": "synchronous", "progress_bar.enabled": False}); L, n = I.KINDS["wide"]; I.THICK = float(sys.argv[2])
os.makedirs(sys.argv[1], exist_ok=True)
for c in map(int, sys.argv[3:]):
    t = time.time(); rng = np.random.default_rng(5000 + c); p = (rng.random(10) * 2 - 1) * I.RANGE
    V = abtem.Potential(I.film(L, rng), gpts=n, slice_thickness=5, parametrization="lobato", projection="infinite").build(lazy=False)
    np.savez(f"{sys.argv[1]}/pot_{c}.npz", V=V.array.astype("f4"), dz=np.array(V.slice_thickness, "f4"), p=p, thick=I.THICK); print(f"POT|{c}|{V.array.shape}|{time.time() - t:.0f} s", flush=True)
