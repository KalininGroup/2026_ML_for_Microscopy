"""raster_count v6: count particles in a 2 x 2 um region from one under-focused bright-field frame.

Physics: a few-nm particle is a weak phase/amplitude object; in focus its contrast is ~1 % and the small ones drown
in shot noise. Under-focus by a few um turns each particle into a Fresnel image: a small particle becomes a dark blob
with a bright fringe, a larger (15-50 nm) faceted particle becomes a dark/bright outline of its edges (fringe width
sqrt(lambda*df) ~ 3 nm at 200 kV, much less than its size). Counting dark blobs alone therefore counts a large
particle several times (one per edge fragment). Here every significant contrast, dark or bright, is segmented
(hysteresis at 3 and 5.5 x robust noise), closed outlines are filled up to the largest expected particle (~80 nm),
and each filled object counts once. An object holds several particles (touching small particles) only if it contains
several solid dark cores: a core counts if it is at least ~4 nm thick (a particle's projected mass) or a sizeable part
(>= 10 %) of the object; the ~2 nm thin Fresnel line fragments of one large particle's outline do not.
Objects longer than 250 nm are support-film edges (holey/lacey carbon fringes), not particles, and are not counted.
Focus sign: under-focus makes the compact objects dark-centred, over-focus bright-centred (fringe inversion); if
bright-centred objects dominate, the defocus is pushed further under (a test that does not depend on the specimen).
A ~28 kx frame (2 nm pixels, ~2.1 um field) covers the whole region, so no stitching and no second stage move is
needed (each stage move lands only 0.7-1.07 of the command, so every extra move adds placement error).
Steps: one stage move to the region centre, beam spread (C2) until the crop is evenly lit, exposure for the dose,
under-focus, one frame; count objects whose centre lies in the central square of the region size. Lens state is
restored.
"""
import math
import numpy as np
from scipy import ndimage as ndi
from skimage import filters, morphology, measure
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Count particles in a region [x0, y0, x1, y1] (nm) with one under-focused BF frame that covers "
                        "the whole region; Fresnel outlines filled, film edges rejected, defocus sign checked.",
         "parameters": {"region_nm": "[x0, y0, x1, y1] in nm"}}


def _setmag(m, mag):
    vals = list(m.optics.magnification.available_values)
    m.optics.magnification.value = min(vals, key=lambda v: abs(math.log(v.nominal / mag)))


def _frame(m, size, exp):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, size, exp)
    return img.data.astype(float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _analyse(a, px, side_nm, lo=3.0, hi=5.0, k=5.0, sigma=1.0, dmax_nm=80.0, lline_nm=250.0, frac=0.1,
             tmin_nm=4.0):
    """Particle count inside the central square, dark- and bright-centred compact objects, robust noise."""
    n = a.shape[0]
    w = max(31, int(150.0 / px) | 1)                   # flat-field window >> particle size (~150 nm)
    lit = ndi.uniform_filter(a, w)
    r = a / np.maximum(lit, 1e-9) - 1.0
    g = ndi.gaussian_filter(r, sigma)
    mad = 1.4826 * np.median(np.abs(g - np.median(g))) + 1e-12
    M = filters.apply_hysteresis_threshold(np.abs(g) / mad, lo, hi)
    M = ndi.binary_closing(M, structure=np.ones((3, 3)))
    M = morphology.remove_small_holes(M, int(np.pi / 4 * (dmax_nm / px) ** 2))   # fill particle outlines
    M = morphology.remove_small_objects(M, 3)
    D = g < -k * mad
    dark, nd = ndi.label(D)                            # dark cores
    dark_area = np.bincount(dark.ravel())
    thick = np.atleast_1d(ndi.maximum(ndi.distance_transform_edt(D), dark, range(nd + 1))) if nd else np.zeros(1)
    dark_cm = np.array(ndi.center_of_mass(-g, dark, range(1, nd + 1))).reshape(-1, 2) if nd else np.zeros((0, 2))
    out, ndom, nbom = [], 0, 0
    for p in measure.regionprops(measure.label(M)):
        if p.axis_major_length * px > lline_nm:        # film edge, not a particle
            continue
        v = g[p.slice][p.image]
        if v.min() < -abs(v.max()):
            ndom += 1
        else:
            nbom += 1
        ids = np.unique(dark[p.slice][p.image])
        big = [i for i in ids[ids > 0] if dark_area[i] >= frac * p.area or thick[i] * px >= tmin_nm]
        if len(big) <= 1:
            out.append(p.centroid)
        else:
            out.extend(dark_cm[i - 1] for i in big)
    if not out:
        return 0, ndom, nbom, float(mad)
    cm = np.array(out)
    half = 0.5 * side_nm / px
    c0 = (n - 1) / 2.0
    ins = (np.abs(cm[:, 0] - c0) < half) & (np.abs(cm[:, 1] - c0) < half)
    return int(ins.sum()), ndom, nbom, float(mad)


def _lit_ok(a, px, side_nm):
    n = a.shape[0]
    half = min(n // 2, int(0.5 * side_nm / px) + 2)
    c = n // 2
    crop = ndi.uniform_filter(a, 15)[c - half:c + half, c - half:c + half]
    return crop.min() > 0.7 * np.percentile(crop, 90), float(np.median(crop))


def run(microscope, region_nm=(0, 0, 2000, 2000), mag=28500, intensity=0.60, defocus_um=-4.0,
        target_counts=150000.0, size=1024):
    m = microscope
    o = m.optics
    x0, y0, x1, y1 = [float(v) for v in region_nm]
    side = max(x1 - x0, y1 - y0)
    df0 = o.focusing.tem.defocus
    i0 = o.intensity
    count, info, notes, med = -1, {}, [], 0.0
    ndark = nbright = 0
    mad = 0.0
    try:
        m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2 * 1e-9, y=(y0 + y1) / 2 * 1e-9))
        _setmag(m, mag)
        df = df0 + defocus_um * 1e-6
        o.focusing.tem.defocus = df
        it, exp, ndef = max(intensity, i0), 3.0, 0
        a, px = None, 1.0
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
            count, ndark, nbright, mad = _analyse(a, px, side)
            if nbright >= ndark and nbright + ndark >= 5 and ndef < 2:   # fringes inverted (over-focus): go under
                df -= 4e-6
                o.focusing.tem.defocus = df
                notes.append("defocus")
                ndef += 1
                count = -1
                continue
            break
        if count < 0 and a is not None:
            count, ndark, nbright, mad = _analyse(a, px, side)
        info = {"px_nm": px, "intensity": round(it, 3), "exposure": round(exp, 2), "median": med,
                "dark_centred": ndark, "bright_centred": nbright, "noise": mad, "retakes": notes}
        print("raster_count", info, "count", count)
    finally:
        o.focusing.tem.defocus = df0
        o.intensity = i0
    return {"count": count, **info}
