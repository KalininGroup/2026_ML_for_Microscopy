"""raster_count v1: count Au particles in a 2 x 2 um region from one defocused bright-field frame.

Physics: a few-nm Au particle is a weak phase/amplitude object; in focus its contrast is ~1 % and the small ones
drown in shot noise. Under-focus by ~2-3 um turns it into a dark Fresnel blob (fringe width sqrt(lambda*df) ~ 2-3 nm),
which is easy to segment. A 28.5 kx frame (2 nm pixels, ~2.1 um field) covers the whole region, so no stitching is
needed. The beam is spread (C2 intensity) until it lights the whole crop evenly; exposure time is raised to keep the
dose per pixel high. Steps: go to the region centre, spread beam, defocus, one frame, flat-field by a local mean,
Gaussian smoothing, threshold at k x robust noise, count connected blobs whose centroid lies in the central
2000 x 2000 nm square. Lens state is restored afterwards.
"""
import math
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Count Au particles in a region [x0, y0, x1, y1] (nm) with one under-focused BF frame.",
         "parameters": {"region_nm": "[x0, y0, x1, y1] in nm"}}


def _setmag(m, mag):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / mag)))


def _frame(m, size, exp):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    return img.data.astype(float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _count(a, px, side_nm, k=5.0, sigma=1.0):
    n = a.shape[0]
    lit = ndi.uniform_filter(a, 31)
    r = a / np.maximum(lit, 1e-9) - 1.0
    g = ndi.gaussian_filter(r, sigma)
    mad = 1.4826 * np.median(np.abs(g - np.median(g)))
    lab, nl = ndi.label(g < -k * mad)
    if nl == 0:
        return 0, 0.0
    cm = np.array(ndi.center_of_mass(-g, lab, range(1, nl + 1)))
    half = 0.5 * side_nm / px
    c0 = (n - 1) / 2.0
    ins = (np.abs(cm[:, 0] - c0) < half) & (np.abs(cm[:, 1] - c0) < half)
    return int(ins.sum()), float(mad)


def _lit_ok(a, px, side_nm):
    n = a.shape[0]
    half = int(0.5 * side_nm / px) + 2
    c = n // 2
    crop = ndi.uniform_filter(a, 15)[max(0, c - half):c + half, max(0, c - half):c + half]
    return crop.min() > 0.7 * np.percentile(crop, 90), float(np.median(crop))


def run(microscope, region_nm=(0, 0, 2000, 2000), mag=28500, intensity=0.60, defocus_um=-2.5,
        target_counts=150000.0, k=5.0):
    m = microscope
    o = m.optics
    x0, y0, x1, y1 = [float(v) for v in region_nm]
    side = max(x1 - x0, y1 - y0)
    df0 = o.focusing.tem.defocus
    i0 = o.intensity
    mag0 = o.magnification.value
    count, info = -1, {}
    try:
        m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2 * 1e-9, y=(y0 + y1) / 2 * 1e-9))
        _setmag(m, mag)
        o.focusing.tem.defocus = df0 + defocus_um * 1e-6
        it, exp = max(intensity, i0), 3.0
        for _ in range(6):
            o.intensity = it
            a, px = _frame(m, 1024, exp)
            ok, med = _lit_ok(a, px, side)
            if ok and med > 0.3 * target_counts:
                break
            if ok:
                exp = min(20.0, exp * target_counts / max(med, 1.0))
            else:
                it += 0.05
        count, mad = _count(a, px, side, k)
        info = {"px_nm": px, "intensity": it, "exposure": exp, "median": med, "noise": mad}
        print("raster_count", info, "count", count)
    finally:
        o.focusing.tem.defocus = df0
        o.intensity = i0
    return {"count": count, **info}
