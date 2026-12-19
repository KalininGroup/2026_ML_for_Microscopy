"""M2 - rellenadores clasicos. Todos reciben `masked` (2D con NaN = faltante) y devuelven la imagen rellena."""
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import griddata
from skimage.restoration import inpaint_biharmonic


def _norm(img):
    mask = np.isnan(img)
    lo, hi = np.nanmin(img), np.nanmax(img)
    scale = hi - lo if hi > lo else 1.0
    return (np.where(mask, 0.0, img) - lo) / scale, mask, lo, scale


def biharmonic(masked):
    x, mask, lo, scale = _norm(masked)
    if not mask.any():
        return masked.copy()
    out = inpaint_biharmonic(x, mask)
    return np.where(mask, out * scale + lo, masked)


def linear_scatter(masked):
    """Interpolacion lineal sobre los puntos conocidos; el borde usa el vecino mas cercano."""
    mask = np.isnan(masked)
    yy, xx = np.nonzero(~mask)
    pts = np.column_stack([yy, xx])
    vals = masked[~mask]
    gy, gx = np.nonzero(mask)
    q = np.column_stack([gy, gx])
    out = masked.copy()
    if len(q) == 0:
        return out
    v = griddata(pts, vals, q, method="linear")
    bad = np.isnan(v)
    if bad.any():
        v[bad] = griddata(pts, vals, q[bad], method="nearest")
    out[mask] = v
    return out


def normalized_conv(masked, sigmas=(1, 2, 4, 8, 16, 32, 64)):
    """Convolucion normalizada multiescala: de fino a grueso, usa la escala mas pequena con datos suficientes."""
    mask = np.isnan(masked)
    known = (~mask).astype(float)
    x = np.where(mask, 0.0, masked)
    out = np.full(masked.shape, np.nan)
    for s in sigmas:
        den = ndi.gaussian_filter(known, s, mode="reflect")
        num = ndi.gaussian_filter(x, s, mode="reflect")
        est = num / np.maximum(den, 1e-12)
        sel = mask & np.isnan(out) & (den > 0.2)
        out[sel] = est[sel]
    out[mask & np.isnan(out)] = np.nanmean(masked)
    res = masked.copy()
    res[mask] = out[mask]
    return res


def column_interp(masked):
    """Interpolacion vertical por columna: util para lineas de escaneo saltadas y cortes."""
    out = masked.copy()
    h, w = masked.shape
    rows = np.arange(h)
    for j in range(w):
        col = masked[:, j]
        ok = ~np.isnan(col)
        if ok.sum() == 0:
            continue
        out[~ok, j] = np.interp(rows[~ok], rows[ok], col[ok])
    return out


FILLERS = {
    "biharmonic": biharmonic,
    "linear": linear_scatter,
    "normconv": normalized_conv,
    "column": column_interp,
}


def run_all(masked, names=None):
    names = names or list(FILLERS)
    return {n: FILLERS[n](masked) for n in names}
