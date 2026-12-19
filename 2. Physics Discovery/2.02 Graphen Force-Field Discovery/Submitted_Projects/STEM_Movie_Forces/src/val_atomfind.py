"""Validate the image-based atom finder against the coordinates supplied with challenge 2.2 (all 50 frames)."""
import sys, json, numpy as np; sys.path.insert(0, "../tool")
from atomfind import find_atoms, match, lattice_cc_px
im = np.load('3DStack13-1-exp.npy')[..., 0]; L = np.load('3DStack13-1-coord.npy', allow_pickle=True)[()]; ks = sorted(L)
a = float(np.median([lattice_cc_px(im[f]) for f in range(0, 50, 5)]))
rows, det = [], {}
for f in range(50):
    p, info = find_atoms(im[f], a_cc=a); r = match(p, L[ks[f]], 0.33 * a); r.update(frame=f, **info); rows.append(r); det[f] = p
keys = ['precision', 'recall', 'rms_err_px', 'dopant_precision', 'dopant_recall']
summ = {k: round(float(np.mean([r[k] for r in rows])), 3) for k in keys}; summ['a_cc_px'] = round(a, 3); summ['tol_px'] = round(0.33 * a, 2)
print(summ); json.dump(dict(summary=summ, frames=rows), open('val_atomfind.json', 'w'), indent=1, default=float)
np.save('coords_from_images.npy', np.array(det, dtype=object), allow_pickle=True)
