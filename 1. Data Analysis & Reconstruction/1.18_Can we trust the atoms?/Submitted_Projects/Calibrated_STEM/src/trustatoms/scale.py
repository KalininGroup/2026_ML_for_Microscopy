"""Label-free scale normalisation for transfer to images at other magnifications (Wei).

POST-FREEZE EXTENSION (declared): the frozen ParticleLocSeg method assumes column spacings
similar to its development data (≈8–18 px). Images at other magnifications are resampled so
that their dominant lattice period equals TARGET_PERIOD_PX, chosen a priori as the typical
spacing of the synthetic validation scenes (no tuning on any transfer data). The frozen
pipeline runs on the resampled image; coordinates and sigmas are mapped back.
"""

import numpy as np

TARGET_PERIOD_PX = 11.0


def dominant_period(image, lo=4.0):
    """Dominant lattice period (px) from the peak of the radially averaged power spectrum."""
    img = np.asarray(image, float)
    img = img - img.mean()
    h, w = img.shape
    win = np.outer(np.hanning(h), np.hanning(w))
    F = np.abs(np.fft.fftshift(np.fft.fft2(img * win))) ** 2
    yy, xx = np.indices(F.shape)
    fy = (yy - h // 2) / h
    fx = (xx - w // 2) / w
    fr = np.hypot(fy, fx)
    nb = 200
    bins = np.linspace(0, 0.5, nb + 1)
    idx = np.clip(np.digitize(fr.ravel(), bins) - 1, 0, nb - 1)
    prof = np.bincount(idx, F.ravel(), nb) / np.maximum(np.bincount(idx, minlength=nb), 1)
    fc = 0.5 * (bins[1:] + bins[:-1])
    # ignore the low-frequency envelope (periods > half the image) and periods < lo px
    valid = (fc > 2.0 / min(h, w)) & (fc < 1.0 / lo)
    # whiten the 1/f background so the lattice peak dominates
    prof_w = prof * fc**2
    k = np.argmax(np.where(valid, prof_w, -np.inf))
    return float(1.0 / fc[k])


def zoom_factor(image, target=TARGET_PERIOD_PX):
    return float(np.clip(target / dominant_period(image), 0.05, 2.0))


def resample(image, z):
    from skimage.transform import rescale

    if abs(z - 1) < 1e-3:
        return np.asarray(image, float)
    return rescale(np.asarray(image, float), z, order=1, anti_aliasing=z < 1, preserve_range=True)


def to_original(xy, z, shape):
    xy = np.asarray(xy, float).reshape(-1, 2)
    out = (xy + 0.5) / z - 0.5
    out[:, 0] = np.clip(out[:, 0], 0, shape[1] - 1e-3)
    out[:, 1] = np.clip(out[:, 1], 0, shape[0] - 1e-3)
    return out


def run_scaled(method, image, estimator="period"):
    from . import pipeline

    z = zoom_factor(image) if estimator == "period" else zoom_factor_peaks(image)
    small = resample(image, z)
    r = pipeline.run_method(method, small)
    out = dict(r)
    out["xy"] = to_original(r["xy"], z, image.shape)
    if r.get("sigma") is not None:
        out["sigma"] = np.asarray(r["sigma"]) / z
    if r.get("erased_xy") is not None:
        out["erased_xy"] = to_original(r["erased_xy"], z, image.shape)
    out["zoom"] = z
    return out


# ---------------------------------------------------------------------------------------------
# POST-HOC (after the Wei transfer run; declared): nearest-column spacing from the 2-D
# autocorrelation. The spectral period above measures the *unit-cell* period, which for lattices
# with a basis (dumbbells, two sublattices, honeycomb) is 1.7-3x the nearest-column distance, so
# resampling to an 11 px period merges neighbouring columns. Developed and checked only on a
# procedural benchmark with known column positions (scripts/scale_benchmark.py) and on the
# ParticleLocSeg validation split; applied once to Wei.
# ---------------------------------------------------------------------------------------------
TARGET_NN_PX = 11.0


def _acf(image):
    from scipy.ndimage import gaussian_filter

    img = np.asarray(image, float)
    img = 2.0 * np.sqrt(np.clip(img - img.min(), 0, None) + 3.0 / 8.0)  # variance-stabilise
    h, w = img.shape
    bg = gaussian_filter(img, max(h, w) / 16.0)  # remove slow background / thickness ramps
    x = (img - bg) * np.outer(np.hanning(h), np.hanning(w))
    F = np.abs(np.fft.fft2(x, s=(2 * h, 2 * w))) ** 2
    a = np.fft.fftshift(np.real(np.fft.ifft2(F)))
    a[h, w] = a[h, w - 1]  # drop the white-noise spike at zero lag
    a = gaussian_filter(a, 0.8)
    return a / a[h, w], (h, w)


def column_spacing(image, rel=0.35, lo=2.5):
    """Nearest-column distance (px) from the anisotropic part of the 2-D autocorrelation.

    The radially averaged ACF (which contains the isotropic central peak of a single column) is
    subtracted; what remains are the directional inter-column correlation peaks, including a
    nearest-neighbour peak sitting on the shoulder of the central peak (dumbbells, honeycomb).
    Among local maxima of the residual with height >= ``rel`` x the strongest, the distance of
    the nearest symmetric pair is returned. Falls back to the spectral period if none is found.
    """
    from scipy.ndimage import maximum_filter

    a, (h, w) = _acf(image)
    R = int(min(h, w) / 3)
    sub = a[h - R : h + R + 1, w - R : w + R + 1]
    yy, xx = np.mgrid[-R : R + 1, -R : R + 1]
    r = np.hypot(yy, xx)
    nb = 4 * R
    rb = np.minimum((r * 4).astype(int), nb - 1)
    prof = np.bincount(rb.ravel(), sub.ravel(), nb) / np.maximum(np.bincount(rb.ravel(), minlength=nb), 1)
    res = sub - prof[rb]
    valid = (r >= lo) & (r < R - 1)
    is_max = (res == maximum_filter(res, size=3)) & valid & (res > 0)
    hts, rs = res[is_max], r[is_max]
    if len(hts) == 0:
        return dominant_period(image)
    keep = hts >= rel * hts.max()
    rs = np.sort(rs[keep])
    return float(np.median(rs[:2]))


def zoom_factor_nn(image, target=TARGET_NN_PX):
    return float(np.clip(target / column_spacing(image), 0.05, 2.0))


def column_spacing_peaks(image, max_period=33.0, z_strong=8.0, min_peaks=12):
    """Nearest-column distance (px) from the frozen finder's strongest detections.

    The image is never upsampled (interpolation correlates the noise and breaks the noise
    model); it is downsampled only if the spectral (unit-cell) period exceeds ``max_period``
    px, which still resolves a basis with nearest-column distance >= ~period/3. Frozen F*
    parameters; median NN distance of detections with z > ``z_strong``. Falls back to the
    spectral period when fewer than ``min_peaks`` strong detections exist.
    """
    from scipy.spatial import cKDTree

    from .finder import FinderParams, find_columns

    P = dominant_period(image)
    z1 = float(min(1.0, max_period / P))
    img = resample(image, z1)
    try:
        params = _frozen_params()
        out = find_columns(img, params)
    except Exception:
        return P
    xy, z = out["xy"], out["z"]
    xy = xy[z > z_strong]
    if len(xy) < min_peaks:
        return P
    d = cKDTree(xy).query(xy, 2)[0][:, 1]
    return float(np.median(d) / z1)


_PARAMS = None


def _frozen_params():
    global _PARAMS
    if _PARAMS is None:
        import json

        from .data import ROOT
        from .finder import FinderParams

        _PARAMS = FinderParams(**json.loads((ROOT / "configs" / "finder_tuned.json").read_text())["params"])
    return _PARAMS


def zoom_factor_peaks(image, target=TARGET_NN_PX):
    return float(np.clip(target / column_spacing_peaks(image), 0.05, 2.0))
