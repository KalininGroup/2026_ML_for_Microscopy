"""Projected Si-C lengths and C-C strain vs distance from Si in relaxed MACE models (same binning as data_strain.py)."""
import sys, numpy as np
from ase.io import read
from ase.neighborlist import neighbor_list
bins = np.array([0, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0, 12.0])
p = read("models/pristine.extxyz"); i, j, d = neighbor_list("ijd", p, 1.7); cc0 = d.mean()
print("MACE C-C %.4f Å" % cc0)
for name in sys.argv[1:]:
    s = read(f"models/{name}.extxyz"); sym = np.array(s.get_chemical_symbols())
    k = int(np.where(sym == "Si")[0][0])
    i, j, D = neighbor_list("ijD", s, 2.2)
    m = i == k; dsi = D[m]; print(f"{name}: Si CN {m.sum()}  Si-C 3D {np.linalg.norm(dsi,axis=1).mean():.3f}  proj {np.linalg.norm(dsi[:,:2],axis=1).mean():.3f} Å  proj ratio {np.linalg.norm(dsi[:,:2],axis=1).mean()/cc0:.3f}  Si height {s.positions[k,2]-s.positions[j[m],2].mean():+.2f} Å")
    c = (sym[i] == "C") & (sym[j] == "C") & (i < j) & (np.linalg.norm(D, axis=1) < 1.8)
    L = np.linalg.norm(D[c][:, :2], axis=1)
    mid = s.positions[i[c]] + 0.5 * D[c]
    dm = np.linalg.norm(((mid - s.positions[k])[:, :2] + 0.5 * s.cell.diagonal()[:2]) % s.cell.diagonal()[:2] - 0.5 * s.cell.diagonal()[:2], axis=1)
    b = np.digitize(dm, bins) - 1
    print("   strain %:", " ".join(f"{bins[q]:.0f}-{bins[q+1]:.0f}:{(L[b==q].mean()/cc0-1)*100:+.2f}" for q in range(len(bins)-1) if (b == q).any()))
