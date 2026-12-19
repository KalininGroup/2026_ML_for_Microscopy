"""Atom-finder bias near Si: simulate HAADF (abTEM, 100 kV) of relaxed models, locate atoms with a centroid finder,
compare with true projected positions. Bias = finder - truth for Si-C and C1-C2 projected distances."""
import sys, numpy as np, abtem, warnings
warnings.filterwarnings("ignore")
from ase.io import read
from scipy import ndimage
from scipy.spatial import cKDTree
from forward import geometry
PX = 0.1587

def simulate(atoms):
    a = atoms.copy(); a.center(axis=2, vacuum=4.0)
    pot = abtem.Potential(a, sampling=0.04, slice_thickness=1.0, projection="infinite")
    probe = abtem.Probe(energy=100e3, semiangle_cutoff=30, Cs=0, defocus=0)
    scan = abtem.GridScan(start=(0, 0), end=a.cell.diagonal()[:2], sampling=PX)
    det = abtem.AnnularDetector(inner=80, outer=200)
    img = probe.scan(pot, scan=scan, detectors=det).compute(progress_bar=False)
    return img.gaussian_filter(0.45).array, a  # source size ~0.45 Å (sigma)

def find(img, truth_xy, win=2):
    """local maxima seeded at nearest pixel to each true atom (pure centroid bias, no detection errors)."""
    out = []
    for x, y in truth_xy:
        i, j = int(round(x / PX)), int(round(y / PX))
        for _ in range(3):  # climb to local max
            sl = img.take(range(i - 1, i + 2), axis=0, mode="wrap").take(range(j - 1, j + 2), axis=1, mode="wrap")
            di, dj = np.unravel_index(sl.argmax(), sl.shape); i += di - 1; j += dj - 1
        sl = img.take(range(i - win, i + win + 1), axis=0, mode="wrap").take(range(j - win, j + win + 1), axis=1, mode="wrap")
        sl = sl - sl.min(); w = np.arange(-win, win + 1)
        out.append(((i + (sl.sum(1) * w).sum() / sl.sum()) * PX, (j + (sl.sum(0) * w).sum() / sl.sum()) * PX))
    return np.array(out)

if __name__ == "__main__":
  for name in sys.argv[1:]:
    atoms = read(f"models/{name}.extxyz")
    img, a = simulate(atoms)
    true = a.positions[:, :2] % a.cell.diagonal()[:2]
    fnd = find(img, true)
    b = a.copy(); b.positions[:, :2] = fnd
    o_true, g = geometry(a)[:2]; o_fnd, gf = geometry(b)[:2]
    k = a.get_chemical_symbols().index("Si")
    print(f"{name}: I(Si)/I(C) peak = {img.max() / np.percentile(img, 99):.2f}")
    print("   truth :", np.round(o_true, 3), f"Si-C proj {g['SiC_proj']:.3f}")
    print("   finder:", np.round(o_fnd, 3), f"Si-C proj {gf['SiC_proj']:.3f}")
    np.save(f"models/{name}_haadf.npy", img)
