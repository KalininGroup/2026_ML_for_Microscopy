"""Classical detector: blobs at many scales on the BSD sum (dark and bright) and on the relief integrated from the two slopes;
each blob is outlined at half of its own contrast, then touching bodies are split by a watershed on the distance map."""

import numpy as np
from scipy import ndimage as ndi
from skimage import measure, segmentation, morphology, feature

G = ndi.gaussian_filter
DEFAULT = dict(
    T=6.0,
    s_min=2.0,
    s_max=64.0,
    step=1.41421,
    s0=2.0,
    level=0.5,
    split=0.25,
    relief=True,
    T_relief=8.0,
    overlap=0.4,
    smooth=1.5,
    C=1.0,
)


def spread(a):
    return 1.4826 * np.median(np.abs(a - np.median(a)))


def relief(X, Y):
    """Height-like map from the slopes by Fourier integration. Measured on the left half: NE+SE-NW-SW changes along the image rows
    (top to bottom), NW+NE-SW-SE along the columns, so the detector is turned by 90 degrees against the image."""
    gy, gx = X - X.mean(), Y - Y.mean()
    n, m = gy.shape
    gy, gx = np.pad(gy, 64, "reflect"), np.pad(gx, 64, "reflect")
    fy, fx = np.meshgrid(np.fft.fftfreq(gy.shape[0]), np.fft.fftfreq(gy.shape[1]), indexing="ij")
    q = (2 * np.pi) ** 2 * (fx**2 + fy**2)
    q[0, 0] = 1
    H = np.fft.ifft2((-2j * np.pi) * (fy * np.fft.fft2(gy) + fx * np.fft.fft2(gx)) / q).real
    return H[64 : 64 + n, 64 : 64 + m]


def blobs(a, T, p):
    """Extrema of the difference of Gaussians over position and scale, stronger than T times the spread of the finest scale."""
    ss = p["s_min"] * p["step"] ** np.arange(0, np.log(p["s_max"] / p["s_min"]) / np.log(p["step"]) + 1e-6)
    R = np.stack([G(a, s, mode="nearest") - G(a, 1.6 * s, mode="nearest") for s in ss])
    floor = T * spread(G(a, p["s0"]) - G(a, 1.6 * p["s0"]))
    out = []
    for pol in (1, -1):
        V = pol * R
        mx = ndi.maximum_filter(V, size=(3, 5, 5), mode="nearest")
        for k, y, x in np.argwhere((V == mx) & (V > floor)):
            out.append((V[k, y, x], pol, ss[k], y, x))
    return sorted(out, reverse=True)


def outline(a, seeds, p, floor=0.0):
    """Half-contrast outline of each seed, strongest first; a seed inside an object already taken is dropped."""
    H, W = a.shape
    lab = {1: np.zeros((H, W), "i4"), -1: np.zeros((H, W), "i4")}
    info = {}
    n = 0
    sm = G(a, p["smooth"], mode="nearest")
    for v, pol, s, y, x in seeds:
        if lab[pol][y, x]:
            continue
        r = int(np.ceil(6 * s))
        y0, x0 = max(0, y - r), max(0, x - r)
        c = pol * sm[y0 : y + r + 1, x0 : x + r + 1]
        yy, xx = np.ogrid[y0 : y0 + c.shape[0], x0 : x0 + c.shape[1]]
        d2 = (yy - y) ** 2 + (xx - x) ** 2
        # background: a ring around the blob without the objects already outlined, so that a gap between two objects is not an object
        free = (lab[1][y0 : y + r + 1, x0 : x + r + 1] == 0) & (lab[-1][y0 : y + r + 1, x0 : x + r + 1] == 0)
        ring = (d2 > (2.5 * s) ** 2) & (d2 < (5 * s) ** 2)
        core = c[d2 <= max(2, (0.7 * s) ** 2)]
        bg, pk = np.median(c[ring & free] if (ring & free).sum() > 0.15 * ring.sum() else c[ring]), np.median(core)
        if pk - bg <= p["C"] * floor:
            continue
        for lev in (p["level"], 0.6, 0.7, 0.8):
            L, _ = ndi.label(c > bg + lev * (pk - bg))
            l = L[y - y0, x - x0]
            if l == 0:
                break
            m = L == l
            # leaks: reaches the rim of the window that is not the rim of the image
            rim = (
                (m[0].any() and y0 > 0)
                or (m[-1].any() and y + r < H - 1)
                or (m[:, 0].any() and x0 > 0)
                or (m[:, -1].any() and x + r < W - 1)
            )
            if not rim:
                break
        else:
            l = 0
        if l == 0:
            continue
        m = ndi.binary_fill_holes(m)
        old = lab[pol][y0 : y0 + m.shape[0], x0 : x0 + m.shape[1]]
        if m.sum() < np.pi * p["s_min"] ** 2 or (old[m] > 0).mean() > p["overlap"]:
            continue
        n += 1
        old[m & (old == 0)] = n
        info[n] = dict(pol=pol, strength=float(v), scale=float(s))
    return lab, info


def split(lab, k):
    """Split bodies with a neck: watershed on the distance map, maxima deeper than k times their own distance."""
    out = np.zeros_like(lab)
    n = 0
    for r in measure.regionprops(lab):
        sl = r.slice
        m = np.pad(r.image, 1)
        D = G(ndi.distance_transform_edt(m), 1) * m
        mk = measure.label(morphology.h_maxima(D, max(k * D.max(), 0.75)))
        L = segmentation.watershed(-D, mk, mask=m)[1:-1, 1:-1]
        o = out[sl]
        for i in range(1, L.max() + 1):
            n += 1
            o[L == i] = n
    return out


def merge(layers, p):
    """Put label layers on one image; a later region is kept where free, and dropped when mostly covered."""
    out = np.zeros_like(layers[0])
    n = 0
    for lab in layers:
        for r in measure.regionprops(lab):
            o = out[r.slice]
            free = r.image & (o == 0)
            if free.sum() < (1 - p["overlap"]) * r.area or free.sum() < np.pi * p["s_min"] ** 2:
                continue
            n += 1
            o[free] = n
    return out


def detect(d, **kw):
    p = {**DEFAULT, **kw}
    a = d["sum"]
    unit = spread(G(a, p["s0"]) - G(a, 1.6 * p["s0"]))
    lab, _ = outline(a, blobs(a, p["T"], p), p, p["T"] * unit)
    layers = [split(lab[1], p["split"]), split(lab[-1], p["split"])]
    if p["relief"] and d["dx"] is not None:
        H = relief(d["dx"], d["dy"])
        H = H - G(H, 32)
        lb, _ = outline(H, blobs(H, p["T_relief"], p), p, p["T_relief"] * spread(G(H, p["s0"]) - G(H, 1.6 * p["s0"])))
        layers += [split(lb[1], p["split"]), split(lb[-1], p["split"])]
    return merge(layers, p)
