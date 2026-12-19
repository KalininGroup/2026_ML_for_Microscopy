# real data spot check: BEACON HfO2 defocus stack (7 HAADF images, applied C1 -9..9 nm, Zenodo 13891904).
# does a sharpness metric peak at the applied zero? normalized variance (BEACON) vs our gradient energy
import sys
import numpy as np, h5py

f = h5py.File("data/beacon_13891904/AberrationStack_HfO2_C1.emd", "r")
d = np.array(f["data/aberration_stack/data"], dtype=float)
c1 = np.linspace(-9, 9, len(d))
for z, im in zip(c1, d):
    im = im[100:-100, 100:-100]   # skip edges
    nv = im.var() / im.mean()**2
    gy, gx = np.gradient(im)
    ge = (gx**2 + gy**2).mean() / im.mean()**2
    print(f"C1 {z:+5.1f} nm   normalized variance {nv:.4f}   gradient energy {ge:.4f}")
