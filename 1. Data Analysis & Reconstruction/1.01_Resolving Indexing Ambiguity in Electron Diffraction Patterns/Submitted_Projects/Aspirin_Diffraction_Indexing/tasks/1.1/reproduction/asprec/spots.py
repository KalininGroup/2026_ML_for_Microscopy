"""Spot finding and integration on the raw 512x512 frames.

Detector facts measured from the mean of all frames (scratch/mean_frame.npy):
rows/columns 255 and 256 collect 1.62x the counts of their neighbours (wide
chip-edge pixels).  They are flat-fielded for detection and their extra width
is treated as a geometric gap (see `unseam`)."""
import numpy as np
from PIL import Image
from scipy import ndimage as nd

SEAM_GAIN = 1.62          # measured: far-field mean of seam rows / neighbours
SEAM = (255, 256)


def load(path):
    with Image.open(path) as im:
        a = np.array(im)
    assert a.shape == (512, 512), a.shape
    return a.astype(np.float64)


def flatfield(a):
    w = np.ones(512)
    w[list(SEAM)] = SEAM_GAIN
    return a / w[:, None] / w[None, :]


def unseam(xy, gain=SEAM_GAIN):
    """Map raw pixel coordinates to a uniform-pitch frame: each of the two seam
    pixels is `gain` pixels wide, so everything beyond the seam shifts outward."""
    xy = np.asarray(xy, float)
    extra = gain - 1.0
    d = xy - 255.5
    # inside the seam pixels positions stretch linearly; beyond them a constant shift
    return xy + np.clip(d, -1, 1) * extra


def find_spots(path, snr_min=5.0):
    """Returns dict with beam centre (raw px), spot centroids (raw px), integrated
    net intensities, sigma, peak height, local background, and frame statistics."""
    raw = load(path)
    a = flatfield(raw)
    g = nd.gaussian_filter(a, 1.0)
    # smooth diffuse background: median over a window much wider than a spot
    bg = nd.median_filter(nd.zoom(a, 0.5, order=1), 15)
    bg = nd.zoom(bg, 2.0, order=1)
    bg = nd.gaussian_filter(bg, 2.0)
    resid = a - bg
    # noise model: local robust scatter (MAD) of the smoothed residual itself,
    # so the detection statistic is in units of the empirical local noise
    gs = nd.gaussian_filter(resid, 1.0)
    sub = np.abs(gs[::2, ::2])
    mad = nd.median_filter(sub, 25)
    sig = 1.4826 * nd.zoom(mad, 2.0, order=1) + 1e-6
    z = gs / sig
    peak = (gs == nd.maximum_filter(gs, 7)) & (z > snr_min)
    ij = np.argwhere(peak)
    ij = ij[((ij >= 8) & (ij < 504)).all(1)]
    # direct beam: brightest smoothed blob
    g5 = nd.gaussian_filter(a, 3.0)
    ci = np.unravel_index(np.argmax(g5), g5.shape)
    out = dict(frame=str(path).split('/')[-1], max=float(raw.max()), total=float(raw.sum()))
    yy, xx = np.mgrid[-9:10, -9:10]
    d2 = yy ** 2 + xx ** 2

    ann = (d2 >= 49) & (d2 <= 81)
    Aann = np.c_[np.ones(ann.sum()), xx[ann], yy[ann]]

    def measure(i, j, rad2=20.0):
        if not (9 <= i < 503 and 9 <= j < 503):
            return None
        win = a[i - 9:i + 10, j - 9:j + 10]
        # planar local background from the annulus (two passes, clipping outliers
        # such as neighbouring spots); a sloped halo otherwise biases centroids
        v = win[ann]
        keep = np.ones(len(v), bool)
        for _ in range(2):
            coef = np.linalg.lstsq(Aann[keep], v[keep], rcond=None)[0]
            rr = v - Aann @ coef
            bs = 1.4826 * np.median(np.abs(rr[keep])) + 1e-6
            keep = np.abs(rr) < 3 * bs
            if keep.sum() < 20:
                keep[:] = True; break
        plane = coef[0] + coef[1] * xx + coef[2] * yy
        w = win - plane
        cy = cx = 0.0
        for _ in range(8):
            u = w * np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * 2.0 ** 2))
            s = u.sum()
            if s <= 0:
                break
            # for a Gaussian spot of width sp under a Gaussian window of width sw
            # the windowed first moment is shrunk by sw^2/(sw^2+sp^2); iterate to
            # the fixed point where the window is centred on the spot
            ny = (u * (yy - cy)).sum() / s; nx = (u * (xx - cx)).sum() / s
            cy = float(np.clip(cy + 1.5 * ny, -4, 4)); cx = float(np.clip(cx + 1.5 * nx, -4, 4))
        ap = ((yy - cy) ** 2 + (xx - cx) ** 2) <= rad2
        n = ap.sum()
        net = w[ap].sum()
        sig = np.sqrt(max(win[ap].sum(), 0) + n * bs ** 2 * (1 + n / keep.sum()))
        u = np.clip(w, 0, None) * ap
        s = u.sum() + 1e-9
        mxx = (u * (xx - cx) ** 2).sum() / s; myy = (u * (yy - cy) ** 2).sum() / s
        return (j + cx, i + cy, net, sig, w[9, 9], coef[0], mxx, myy)

    c = measure(*ci, rad2=36.0)
    if c is None:
        out.update(ok=False, reason='beam_at_edge'); return out
    out.update(ok=True, beam=(c[0], c[1]), beam_I=c[2], beam_shape=(c[6], c[7]))
    rows = []
    for i, j in ij:
        r = np.hypot(i - ci[0], j - ci[1])
        if r < 12:
            continue
        m = measure(i, j)
        if m is None or np.hypot(m[0] - j, m[1] - i) > 2.5:
            continue
        rows.append(m + (z[i, j],))
    out['spots'] = np.array(rows, float).reshape(-1, 9)
    return out
