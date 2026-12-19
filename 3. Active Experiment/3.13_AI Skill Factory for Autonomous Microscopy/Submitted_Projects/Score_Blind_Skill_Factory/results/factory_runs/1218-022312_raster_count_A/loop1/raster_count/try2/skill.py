"""raster_count: count Au particles on holey carbon inside region_nm (about 2 x 2 um) from one image.

Physics / procedure
- The stage is moved to the region centre; one 3 um frame (20 kx, 1024 px) covers the 2 um region, so no tiling is
  needed. The image centre is taken as the stage readback (frame = readback + position in image).
- Illumination: at the start the beam is focused to a small spot. Intensity (C2) is raised in steps until the corners
  of the frame are lit (spread beam); the lit level is checked on small fast images. Intensity is restored at the end.
- Particles are weak dark phase/amplitude-contrast dots (~0.2-1 % of the signal), so a long exposure is needed
  (2 s at 1024 px). Contrast depends strongly on defocus; the start defocus is 0.5-3 um either sign and the readback
  zero is arbitrary. The defocus is scanned relatively (+-3 um) with a metric that is the number of significant dark
  blobs (5 sigma on a band-pass image) in a central crop, which peaks where the particles are well resolved; then
  refined with a finer scan. The defocus is restored to the start value at the end.
- Detection: band-pass (Gaussian 1 px minus Gaussian 10 px), robust noise via MAD, 5 sigma threshold, connected
  components; large components are split by area relative to the median area. Only blobs whose centre is inside the
  region (frame edges / corner vignetting excluded) are counted.
Ignored: drift and rotation (small over a 2 s exposure; rotation of a few degrees moves the region edge by ~50 nm,
changing the count by about 2-3 %).
Returns the count and the measured quantities.
"""
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Move to region centre, spread beam, find best-contrast defocus, image once, count dark blobs.",
         "parameters": {"region_nm": "[x0, y0, x1, y1]"}}


def _grab(m, n, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.array(img.data, float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _band(c):
    return ndi.gaussian_filter(c, 1.0) - ndi.gaussian_filter(c, 10.0)


def _blobs(c, k=5.0):
    s = _band(c)
    mad = 1.4826 * np.median(np.abs(s - np.median(s)))
    mask = -s > k * max(mad, 1e-12)
    lab, n = ndi.label(mask)
    if n == 0:
        return [], mad
    idx = np.arange(1, n + 1)
    area = np.array(ndi.sum(mask, lab, idx))
    com = ndi.center_of_mass(mask, lab, idx)
    return [(a, c_) for a, c_ in zip(area, com) if a >= 2], mad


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
        # illumination: raise intensity until the frame corners are lit as much as the centre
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
        # relative defocus scan: blob count of a 512 px central crop
        def metric(df):
            fo.defocus = float(f0 + df)
            d, px_ = _grab(m, 512, 1.0)
            c = d[64:-64, 64:-64]
            return len(_blobs(c)[0])
        scan = {}
        for df in np.linspace(-3.0e-6, 3.0e-6, 7):
            scan[float(df)] = metric(df)
            n_img += 1
        kb = max(scan, key=lambda k: scan[k])
        for df in (kb - 0.5e-6, kb + 0.5e-6):
            scan[float(df)] = metric(df)
            n_img += 1
        kb = max(scan, key=lambda k: scan[k])
        fo.defocus = float(f0 + kb)
        d, px = _grab(m, 1024, 2.0)
        n_img += 1
        h, w = d.shape
        parts, mad = _blobs(d[60:-60, 60:-60])
        areas = np.array([a for a, c in parts]) if parts else np.array([1.0])
        a1 = float(np.median(areas))
        n = 0
        for a, (r, c) in parts:
            X = sx + (c + 60 - w / 2.0) * px
            Y = sy + (r + 60 - h / 2.0) * px
            if x0 <= X <= x1 and y0 <= Y <= y1:
                n += int(max(1, round(a / a1))) if a > 2.5 * a1 else 1
        res.update(count=int(n), images=n_img, ok=True, intensity_used=best_i, intensity_start=float(i0),
                   defocus_scan={("%.0f" % (k * 1e9)): v for k, v in scan.items()},
                   defocus_change_nm=float(kb * 1e9), pixel_nm=px, noise_rel=float(mad / max(d.mean(), 1e-9)),
                   median_area_px=a1, n_blobs=len(parts), note="intensity and defocus restored at end")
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
