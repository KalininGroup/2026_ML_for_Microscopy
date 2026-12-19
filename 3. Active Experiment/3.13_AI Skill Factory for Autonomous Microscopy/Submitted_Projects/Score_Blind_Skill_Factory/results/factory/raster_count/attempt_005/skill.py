"""raster_count v4: count Au particles in a 2 x 2 um region from one under-focused bright-field frame.

Physics: a few-nm Au particle is a weak phase/amplitude object; in focus its contrast is ~1 % and the small ones
drown in shot noise. Under-focus by a few um turns each particle into a dark Fresnel blob with a bright fringe
(fringe width sqrt(lambda*df) ~ 3 nm at 200 kV), which is easy to segment; the count is flat from -2 to -7 um.
Over-focus inverts the fringes (bright blobs dominate, dark-blob count explodes), near focus the bright fringes
vanish: both are recognised by the ratio of bright to dark blobs, and the defocus is then pushed further under.
A ~28 kx frame (2 nm pixels, ~2.1 um field) covers the whole region, so no stitching and no second stage move is
needed (each stage move lands only 0.7-1.07 of the command, so every extra move adds placement error).
Steps: one stage move to the region centre, beam spread (C2) until the crop is evenly lit, exposure for the dose,
under-focus, one frame; flat-field by a local mean, Gaussian smoothing, threshold at k x robust noise, count
connected dark blobs (flat-field window ~150 nm, so particles up to ~50 nm keep their contrast) whose centroid lies in the central square of the region size. Lens state is restored.
"""
import math
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Count Au particles in a region [x0, y0, x1, y1] (nm) with one under-focused BF frame "
                        "that covers the whole region (defocus sign checked from the Fresnel fringes).",
         "parameters": {"region_nm": "[x0, y0, x1, y1] in nm"}}


def _setmag(m, mag):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / mag)))


def _frame(m, size, exp):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    return img.data.astype(float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _analyse(a, px, side_nm, k=5.0, sigma=1.0):
    """Dark-blob count inside the central square, total dark and bright blob numbers, robust noise."""
    n = a.shape[0]
    w = max(31, int(150.0 / px) | 1)                   # flat-field window >> particle size (~150 nm)
    lit = ndi.uniform_filter(a, w)
    r = a / np.maximum(lit, 1e-9) - 1.0
    g = ndi.gaussian_filter(r, sigma)
    mad = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-12
    lab, nl = ndi.label(g < -k * mad)
    nb = ndi.label(g > k * mad)[1]
    if nl == 0:
        return 0, 0, nb, float(mad)
    cm = np.array(ndi.center_of_mass(-g, lab, range(1, nl + 1)))
    half = 0.5 * side_nm / px
    c0 = (n - 1) / 2.0
    ins = (np.abs(cm[:, 0] - c0) < half) & (np.abs(cm[:, 1] - c0) < half)
    return int(ins.sum()), int(nl), int(nb), float(mad)


def _lit_ok(a, px, side_nm):
    n = a.shape[0]
    half = min(n // 2, int(0.5 * side_nm / px) + 2)
    c = n // 2
    crop = ndi.uniform_filter(a, 15)[c - half:c + half, c - half:c + half]
    return crop.min() > 0.7 * np.percentile(crop, 90), float(np.median(crop))


def run(microscope, region_nm=(0, 0, 2000, 2000), mag=28500, intensity=0.60, defocus_um=-4.0,
        target_counts=150000.0, k=5.0, size=1024):
    m = microscope
    o = m.optics
    x0, y0, x1, y1 = [float(v) for v in region_nm]
    side = max(x1 - x0, y1 - y0)
    df0 = o.focusing.tem.defocus
    i0 = o.intensity
    count, info, notes, med = -1, {}, [], 0.0
    try:
        m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2 * 1e-9, y=(y0 + y1) / 2 * 1e-9))
        _setmag(m, mag)
        df = df0 + defocus_um * 1e-6
        o.focusing.tem.defocus = df
        it, exp = max(intensity, i0), 3.0
        for _ in range(7):
            o.intensity = it
            a, px = _frame(m, size, exp)
            if a.shape[0] * px < 1.03 * side:              # field too small for the region: lower the mag
                mag = mag * a.shape[0] * px / (1.08 * side)
                _setmag(m, mag)
                notes.append("mag")
                continue
            ok, med = _lit_ok(a, px, side)
            if not ok:                                     # crop not evenly lit: spread the beam
                it += 0.05
                notes.append("spread")
                continue
            if med < 0.3 * target_counts:                  # too few counts: longer exposure
                exp = min(20.0, exp * target_counts / max(med, 1.0))
                notes.append("exposure")
                continue
            count, ndark, nbright, mad = _analyse(a, px, side, k)
            if nbright < ndark:                            # over-focus or near focus: go further under
                df -= 3e-6
                o.focusing.tem.defocus = df
                notes.append("defocus")
                continue
            break
        if count < 0:
            count, ndark, nbright, mad = _analyse(a, px, side, k)
        info = {"px_nm": px, "intensity": round(it, 3), "exposure": round(exp, 2), "median": med,
                "dark": ndark, "bright": nbright, "noise": mad, "retakes": notes}
        print("raster_count", info, "count", count)
    finally:
        o.focusing.tem.defocus = df0
        o.intensity = i0
    return {"count": count, **info}
