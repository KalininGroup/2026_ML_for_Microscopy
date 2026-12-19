"""raster_count: count Au particles on holey carbon inside region_nm (about 2 x 2 um) from one 3 um image.

Physics / procedure
- One frame at 20 kx (3 um, 1024 px, ~2.9 nm/px) covers the 2 um region, so no tiling is needed. The stage is moved to
  the region centre; the image centre is taken as the stage readback (frame = readback + position in the image).
  The stage move error (a few hundred nm) is not corrected by registration: the particle density is uniform, so a
  shift of the 2 um window by <0.5 um inside a 3 um frame swaps strips of equal density, changing the count by only
  a few % (Poisson). This would not hold for a non-uniform specimen. Drift over 2 s (~1 nm) and image rotation
  (a few degrees, ~50 nm at the window edge) are negligible for the same reason.
- Illumination: at the start the beam is a small spot. Intensity (C2) is raised until the frame corners are lit as
  much as the centre (checked on tiny fast images); it is restored at the end.
- Contrast: the particles (4-12 nm, only 1.5-4 px) are phase-contrast rings that are weak near focus and strong
  at a few um defocus (the carbon film gives a speckle background of similar rms). Defocus is only known relatively
  (readback zero is arbitrary, start defocus 0.5-3 um), so full 2 s frames are taken at relative defocus steps
  of +3 um (the ring contrast is strong while a ring still reads as one dot; larger defocus splits rings into
  several dots and overcounts); only if fewer than 60 strong dots are found in the central crop are +6, 0, -3 um tried. The metric is the number of strong
  dark peaks of the band-pass image (Gaussian 1 px - Gaussian 6 px, in units of its robust MAD noise); the frame with
  the most peaks is also the frame that is counted, so no extra image is needed. Defocus is restored at the end.
- Counting: connected components of pixels darker than 8 sigma of the band-pass image, centre inside the region.
  Small particles that fall below the threshold are missed (reported as the detection limit); no fitted correction
  factor is applied.
Returns the count and the measured quantities.
"""
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Move to region centre, spread beam, choose a defocus with strong particle contrast, image once, count dark dots.",
         "parameters": {"region_nm": "[x0, y0, x1, y1]"}}

K_SIGMA = 8.0


def _grab(m, n, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.array(img.data, float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _zmap(d):
    b = ndi.gaussian_filter(d, 1.0) - ndi.gaussian_filter(d, 6.0)
    mad = 1.4826 * np.median(np.abs(b - np.median(b)))
    return -b / max(mad, 1e-12), mad


def _centres(z, k):
    mask = z > k
    lab, n = ndi.label(mask)
    if n == 0:
        return []
    return ndi.center_of_mass(mask, lab, np.arange(1, n + 1))


def run(m, region_nm=None, **params):
    res = {"count": 0, "images": 0, "ok": False}
    opt = None
    i0 = f0 = None
    try:
        opt = m.optics
        i0 = opt.intensity
        fo = opt.focusing.tem
        f0 = fo.defocus
        x0, y0, x1, y1 = [float(v) for v in region_nm]
        m.specimen.stage.absolute_move(StagePosition(x=(x0 + x1) / 2e9, y=(y0 + y1) / 2e9))
        p = m.specimen.stage.position
        sx, sy = p.x * 1e9, p.y * 1e9
        n_img = 0
        best_i = i0
        for dI in (0.04, 0.08, 0.10, 0.12, 0.16):
            opt.intensity = float(i0 + dI)
            d, px = _grab(m, 128, 0.1)
            n_img += 1
            cen = float(np.median(d[40:88, 40:88]))
            cor = min(np.median(d[:12, :12]), np.median(d[-12:, -12:]),
                      np.median(d[:12, -12:]), np.median(d[-12:, :12]))
            best_i = float(i0 + dI)
            if cen > 0 and cor > 0.5 * cen and dI >= 0.1:
                break
        opt.intensity = best_i

        scan = {}
        best = {"n": -1}

        def look(df):
            fo.defocus = float(f0 + df)
            d, px_ = _grab(m, 1024, 2.0)
            z, mad = _zmap(d)
            n = len(_centres(z[256:-256, 256:-256], K_SIGMA))
            scan[float(df)] = n
            if n > best["n"]:
                best.update(n=n, d=d, z=z, mad=mad, df=float(df), px=px_)

        look(3e-6)
        n_img += 1
        if best["n"] < 60:
            # no clear dot population at +3 um: the start defocus is unfavourable, search wider
            for df in (6e-6, 0.0, -3e-6):
                look(df)
                n_img += 1
                if best["n"] >= 60:
                    break
        z, px = best["z"], best["px"]
        fo.defocus = float(f0 + best["df"])
        h, w = z.shape
        cs = _centres(z[40:-40, 40:-40], K_SIGMA)
        n = 0
        for r, c in cs:
            X = sx + (c + 40 - w / 2.0) * px
            Y = sy + (r + 40 - h / 2.0) * px
            if x0 <= X <= x1 and y0 <= Y <= y1:
                n += 1
        d = best["d"]
        res.update(count=int(n), images=n_img, ok=True, intensity_used=best_i, intensity_start=float(i0),
                   defocus_scan_um={("%.1f" % (k * 1e6)): v for k, v in scan.items()},
                   defocus_change_nm=float(best["df"] * 1e9), pixel_nm=px, noise_rel=float(best["mad"] / max(d.mean(), 1e-9)),
                   threshold_sigma=K_SIGMA, n_blobs_frame=len(cs),
                   note="intensity and defocus restored at end; stage move error not corrected (uniform density)")
    except Exception as e:
        res["error"] = repr(e)
    try:
        if i0 is not None:
            opt.intensity = float(i0)
        if f0 is not None:
            opt.focusing.tem.defocus = float(f0)
    except Exception:
        pass
    return res
