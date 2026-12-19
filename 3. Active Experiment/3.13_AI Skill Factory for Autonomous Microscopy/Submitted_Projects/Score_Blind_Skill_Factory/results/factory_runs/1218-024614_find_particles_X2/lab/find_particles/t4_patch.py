"""build try3 skill from try2: add the neck-splitting of touching particles"""
B = 'results/factory_runs/1218-024614_find_particles_X2/'
s = open(B + 'loop3/find_particles/try2/skill.py').read()
s = s.replace('''import numpy as np
from scipy import ndimage as ndi
''', '''import numpy as np
from scipy import ndimage as ndi
from skimage.morphology import h_maxima
from skimage.segmentation import watershed
''')
s = s.replace('''STEP_TOL_DEG = 3.0 ''', '''SPLIT_H_NM = 3.0       # touching particles are split at a neck whose depth below the lower of the two radii exceeds this
                       # (about one pixel: the discretisation noise of a distance transform; <= 0 switches splitting off)
STEP_TOL_DEG = 3.0 ''')
s = s.replace('''def _disk(rad):''', '''def _split(sub, h_px):
    """Split a mask of touching particles at its necks. The distance transform of the mask has one maximum per compact
    particle (its radius); two touching particles are joined by a neck, a saddle that lies more than h_px below the
    lower maximum. A rod has a flat ridge (no neck deeper than the pixel noise), so it stays whole. Marker regions are
    the h-maxima of the distance transform; the mask is cut by watershed on it. Returns a list of boolean masks."""
    if h_px <= 0 or sub.sum() < 12:
        return [sub]
    pad = np.pad(sub, 1)
    edt = ndi.distance_transform_edt(pad)
    lab, n = ndi.label(h_maxima(edt, h_px))
    if n < 2:
        return [sub]
    ws = watershed(-edt, lab, mask=pad)
    return [(ws == i)[1:-1, 1:-1] for i in range(1, n + 1)]


def _disk(rad):''')
old = '''        for kk in ks:
            sl = fsl[kk - 1]
            sub = fl[sl] == kk
            if sub.sum() < 6:
                continue
            r0, c0, area, L, W, dA, dark, tn, ring = _measure(sub, sl, r, sig, pxn, edge)
            out.append((r0, c0, dA, L, W, dark, tn, ring, area))
'''
new = '''        for kk in ks:
            sl = fsl[kk - 1]
            sub = fl[sl] == kk
            if sub.sum() < 6:
                continue
            pieces = _split(sub, SPLIT_H_NM / pxn)
            for pc in pieces:
                if pc.sum() < 6:
                    continue
                r0, c0, area, L, W, dA, dark, tn, ring = _measure(pc, sl, r, sig, pxn, edge)
                if len(pieces) > 1:
                    ring = 0.0          # a cut piece is not a closed ring: not used for the edge-doublet thickness
                out.append((r0, c0, dA, L, W, dark, tn, ring, area))
'''
assert old in s
s = s.replace(old, new)
open(B + 'loop3/find_particles/try3/skill.py', 'w').write(s)
print('written', len(s))
