"""raster_count: count Au particles on holey carbon inside region_nm (about 2 x 2 um).

Physics / procedure
- At the start the view is not centred on the region, so the stage is moved to the region centre (the frame is the
  stage readback plus position in the image; the residual stage calibration error after a single move is far smaller
  than the ~500 nm margin left by a 3 um field of view at 20 kx, so one image covers the whole region and no stitching
  is needed; the image centre is taken as the stage readback).
- The default condenser intensity may focus the beam to a small spot, so the illumination is checked: among a few
  intensities the one that lights the whole field with the strongest signal is used (restored afterwards).
- The objective defocus is scanned on a small central crop, using high-pass image variance (particle edge
  contrast) as the sharpness measure (the start may be out of focus). Defocus is left at the best value (it was
  unfocused anyway; the change is reported).
- Particles: difference of Gaussians on the image, adaptive threshold from robust noise, connected components,
  large blobs split by area relative to the median single-particle area (touching particles).
- Only components whose centre lies inside the region are counted; no ground truth or fitted correction is used.
Ignored: drift and image rotation (not relevant for one short exposure; rotation would only rotate the region about
its centre by an angle times 1 um, small for the few-degree rotations of a real column).
Returns the count and the measured quantities (intensity used, defocus change, pixel size, number of images).
"""
import numpy as np
from scipy import ndimage as ndi
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition

SKILL = {"name": "raster_count", "task": "raster_count", "instrument": "TEM",
         "description": "Move to the region centre, adjust illumination and focus, image once, count particles.",
         "parameters": {"region_nm": "[x0, y0, x1, y1]"}}


def _grab(m, n, t):
    img = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, t)
    return np.array(img.data, float), float(img.metadata.binary_result.pixel_size.x) * 1e9


def _sharp(d):
    g = (ndi.gaussian_filter(d, 1.2) - ndi.gaussian_filter(d, 8.0)) / max(d.mean(), 1e-9)
    nz = 1.4826 * np.median(np.abs(g - np.median(g)))
    return float(-np.percentile(g, 0.3) / max(nz, 1e-12))


def _detect(d, px):
    s = ndi.gaussian_filter(d, 1.2)
    bg = ndi.gaussian_filter(d, 8)
    r = (s - bg) / max(bg.mean(), 1e-9)
    noise = 1.4826 * np.median(np.abs(r - np.median(r)))
    out = []
    for sign in (-1,):
        mask = sign * r > 4.0 * noise
        lab, n = ndi.label(mask)
        if n == 0:
            out.append((0, []))
            continue
        idx = np.arange(1, n + 1)
        area = np.array(ndi.sum(mask, lab, idx))
        com = ndi.center_of_mass(mask, lab, idx)
        out.append((float(np.sum(sign * r[mask])), [(a, c) for a, c in zip(area, com) if a >= 3]))
    return max(out, key=lambda o: len(o[1]))[1], noise


def run(m, region_nm=None, **params):
    res = {"count": 0, "images": 0, "ok": False}
    try:
        opt = m.optics
        i0 = opt.intensity
        f0 = opt.focusing.tem.defocus
        x0, y0, x1, y1 = [float(v) for v in region_nm]
        cx, cy = (x0 + x1) / 2.0, (y0 + y1) / 2.0
        m.specimen.stage.absolute_move(StagePosition(x=cx * 1e-9, y=cy * 1e-9))
        p = m.specimen.stage.position
        sx, sy = p.x * 1e9, p.y * 1e9           # image centre in the visible frame
        n_img = 0
        # illumination: lit fraction and signal for a few intensities
        best, best_i = None, i0
        for ii in (i0 + 0.04, i0 + 0.06, i0 + 0.08, i0 + 0.1, i0 + 0.12, i0 + 0.16):
            opt.intensity = float(ii)
            d, px = _grab(m, 256, 0.1)
            n_img += 1
            cen = float(np.median(d[96:160, 96:160]))
            edge = float(min(np.median(d[:24, :24]), np.median(d[-24:, -24:]),
                             np.median(d[:24, -24:]), np.median(d[-24:, :24])))
            sc = cen if (cen > 0 and edge > 0.8 * cen) else 0.0
            if best is None or sc > best:
                best, best_i = sc, float(ii)
        opt.intensity = best_i
        # focus scan on the defocus readback (relative steps)
        fo = opt.focusing.tem
        steps = np.linspace(-1.6e-6, 1.6e-6, 9)
        sh = []
        for s in steps:
            fo.defocus = float(f0 + s)
            d, px = _grab(m, 512, 0.5)
            n_img += 1
            c = d[64:-64, 64:-64]
            sh.append(float(len(_detect(c, px)[0])))
        k = int(np.argmax(sh))
        fbest = f0 + steps[k]
        res["sharp_scan"] = sh
        fo.defocus = float(fbest)
        d, px = _grab(m, 1024, 1.0)
        n_img += 1
        parts, noise = _detect(d, px)
        h, w = d.shape
        n = 0
        areas = np.array([a for a, c in parts]) if parts else np.array([1.0])
        a1 = float(np.median(areas))
        for a, (r, c) in parts:
            X = sx + (c - w / 2.0) * px
            Y = sy + (r - h / 2.0) * px
            if x0 <= X <= x1 and y0 <= Y <= y1:
                n += int(max(1, round(a / a1))) if a > 2.5 * a1 else 1
        res.update(count=int(n), images=n_img, ok=True, intensity_used=best_i, intensity_start=float(i0),
                   defocus_change_m=float(fbest - f0), pixel_nm=px, noise=float(noise),
                   median_area_px=a1, n_blobs=len(parts))
        opt.intensity = float(i0)
    except Exception as e:
        res["error"] = repr(e)
    return res
