"""Integrate opposite detector differences with a zero mean."""

import numpy as np
from scipy.fft import dctn, idctn
def quadrant_height(ne, nw, se, sw):
    """Integrate normalized opposite-quadrant differences by edge least squares."""
    arrays = np.asarray((ne, nw, se, sw), dtype=float)
    ne, nw, se, sw = arrays
    total = arrays.sum(axis=0)
    if not np.isfinite(arrays).all() or np.any(total <= 0):
        raise ValueError("Quadrant data require finite intensities and positive total")
    gx = (ne + se - nw - sw) / total
    gy = (se + sw - ne - nw) / total
    dx = (gx[:, 1:] + gx[:, :-1]) / 2
    dy = (gy[1:] + gy[:-1]) / 2
    rhs = np.zeros_like(total)
    rhs[:, :-1] -= dx
    rhs[:, 1:] += dx
    rhs[:-1] -= dy
    rhs[1:] += dy
    ky, kx = [2 - 2*np.cos(np.pi*np.arange(n) / n) for n in total.shape]
    eigen = ky[:, None] + kx
    eigen[0, 0] = 1
    coeff = dctn(rhs, norm="ortho") / eigen
    coeff[0, 0] = 0
    return idctn(coeff, norm="ortho"), gx, gy

def clean_quadrants(arrays):
    quads = np.array([arrays[q] for q in ("ne","nw","se","sw")])
    valid = np.isfinite(quads).all(axis=0)
    complete_rows = np.flatnonzero(valid.all(axis=1))
    if not len(complete_rows) or not valid[complete_rows[0]:complete_rows[-1]+1].all():
        raise ValueError("Quadrants require a common complete rectangular band of rows")
    start,end = int(complete_rows[0]),int(complete_rows[-1])+1
    height,_,_ = quadrant_height(*quads[:,start:end])
    return np.pad(height,((start,valid.shape[0]-end),(0,0)),constant_values=np.nan)

