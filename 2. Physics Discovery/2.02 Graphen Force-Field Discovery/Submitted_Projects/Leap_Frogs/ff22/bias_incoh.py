"""Fast incoherent HAADF model: I(r) = sum_i Z_i^1.7 P(r - r_i), P = probe intensity (100 kV, 30 mrad, aberration-free)
convolved with a Gaussian source. Used for finder-bias estimates (checked against abTEM in bias_sim.py)."""
import sys, numpy as np
from scipy.special import j1
from ase.io import read
from forward import geometry
from bias_sim import find, PX
LAM = 0.0370  # Å at 100 kV
def probe_profile(r, alpha=0.030, src=0.45):
    k = 2 * np.pi * alpha / LAM
    x = np.maximum(k * r, 1e-9); airy = (2 * j1(x) / x) ** 2
    return airy
def image(atoms, src=0.45, Zexp=1.7):
    L = atoms.cell.diagonal()[:2]; n = np.round(L / PX).astype(int)
    gx = np.arange(n[0]) * L[0] / n[0]; gy = np.arange(n[1]) * L[1] / n[1]
    X, Y = np.meshgrid(gx, gy, indexing="ij"); img = np.zeros_like(X)
    Z = atoms.get_atomic_numbers()
    for (x, y), z in zip(atoms.positions[:, :2], Z):
        dx = (X - x + L[0] / 2) % L[0] - L[0] / 2; dy = (Y - y + L[1] / 2) % L[1] - L[1] / 2
        img += z ** Zexp * probe_profile(np.hypot(dx, dy))
    from scipy.ndimage import gaussian_filter
    return gaussian_filter(img, src / PX, mode="wrap")
if __name__ == "__main__":
    for name in sys.argv[1:]:
        a = read(f"models/{name}.extxyz"); img = image(a)
        b = a.copy(); b.positions[:, :2] = find(img, a.positions[:, :2] % a.cell.diagonal()[:2])
        o, g = geometry(a)[:2]; of, gf = geometry(b)[:2]
        print(name, "truth ", np.round(o, 3), "\n", " " * len(name), "finder", np.round(of, 3))
