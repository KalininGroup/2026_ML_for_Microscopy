"""raster_count v2 = v1 with the detector tuned offline on train seeds 1/3/4 (4096 px frames at -2/-3/-5 um vs true
count, 432 settings: 182 within 15 % on all three; chosen in the middle of the stable zone: -3 um, 2.5 nm smoothing,
core 3 sigma, seed 4 sigma, no closing, min 10 nm2 -> -5.4/-2.8/+2.3 %). v1 dropped objects < 40 nm2 while the Au
particles have a median diameter of 7.6 nm (37-42 % under 7 nm): -24..-37 %.

raster_count v1 (hand-built, teammate audit + decision 16 Dec 23:30, same detector as find_particles v1).

1. Prerequisites: kit_autofocus (validated C2 -> eucentric -> autofocus; lens at focus).
2. ONE stage move to the region centre (approached from -x/-y; region_nm is in absolute specimen coordinates, up to
   ~5 um from the start), then ONE frame: 8300x, 4096 px (1.75 nm/px, 7.1 um field: the 2 x 2 um region with margin),
   spread beam (intensity 0.8), lens at focus - 5 um (dark core + light Fresnel brim), 8 s exposure. No tiling: every
   stage move reaches the picture at a hidden scale 0.84 +- 0.12 (twin audit), tiles would be misplaced; a count is
   robust to a small shift of the whole window (similar density), not to tiles overlapping or leaving gaps.
3. Dark-core detection (find_particles v1); objects inside a band around holes (bright vacuum regions) are dropped
   [not implemented: no band filter needed after tuning], then centres mapped with the known 84 deg / mirrored-y / metadata-pixel
   mapping from the stage reading after the move; count those inside region_nm.
"""
import math
import time

import numpy as np
from scipy import ndimage
from skimage import measure, morphology
from autoscript_tem_microscope_client.enumerations import CameraType
from autoscript_tem_microscope_client.structures import StagePosition
from skillkit import kit_autofocus, kit_set_mag

SKILL = {
    "name": "raster_count",
    "task": "raster_count",
    "instrument": "TEM",
    "description": "Count particles in region_nm: kit_autofocus, one stage move to the region centre, one 4096 px frame "
                   "at 8300x and focus - 5 um, dark-core segmentation, centres inside the region.",
    "parameters": {"mag": 8300, "n": 4096, "exposure_s": 8.0, "intensity": 0.8, "defocus_um": -3.0, "z_core": 3.0,
                   "z_seed": 4.0, "close_nm": 0.0, "min_area_nm2": 10.0, "sig_nm": 2.5, "approach_nm": 200.0},
}

ROT_DEG = 84.0                      # camera vs stage axes (and the image y axis is mirrored)


def fp_grab(m, n, exposure):
    r = m.acquisition.acquire_camera_image(CameraType.BM_CETA, n, exposure)
    return np.asarray(r.data, dtype=float), float(r.metadata.binary_result.pixel_size.x) * 1e9


def fp_min_rect_fill(coords):
    """Area fraction of the smallest bounding rectangle (5 deg steps): square ~1, disc ~0.785."""
    c = coords - coords.mean(0)
    area = float(len(coords))
    best = None
    for a in np.radians(np.arange(0, 90, 5)):
        u = c[:, 0] * math.cos(a) + c[:, 1] * math.sin(a)
        v = -c[:, 0] * math.sin(a) + c[:, 1] * math.cos(a)
        box = (u.max() - u.min() + 1) * (v.max() - v.min() + 1)
        best = box if best is None else min(best, box)
    return area / best


def fp_segment(im, px_nm, z_core=2.5, z_seed=4.0, close_nm=6.0, rod_aspect=2.0, cube_fill=0.88, min_area_nm2=40.0,
               sig_nm=1.5):
    """Dark-core objects: list of dicts x, y (px), eq_nm, aspect, shape."""
    bg = ndimage.gaussian_filter(im, 150.0 / px_nm)
    sm = ndimage.gaussian_filter(im, max(0.5, sig_nm / px_nm))
    lit = bg > 0.3 * np.percentile(bg, 99)
    dev = (sm - bg) / np.sqrt(np.maximum(bg, 1.0))
    med = float(np.median(dev[lit]))
    mad = 1.4826 * float(np.median(np.abs(dev[lit] - med))) + 1e-12
    z = (dev - med) / mad
    core = (z < -z_core) & lit
    lab, nlab = ndimage.label(core)
    if nlab:                                               # hysteresis: keep components that contain a strong seed
        seeds = ndimage.minimum(z, lab, index=np.arange(1, nlab + 1))
        keep = np.zeros(nlab + 1, bool)
        keep[1:] = seeds < -z_seed
        core = keep[lab]
    if close_nm > 0:
        core = ndimage.binary_closing(core, structure=morphology.disk(max(1, int(round(close_nm / px_nm)))))
    core = ndimage.binary_fill_holes(core)
    out = []
    for r in measure.regionprops(measure.label(core)):
        area = r.area * px_nm ** 2
        if area < min_area_nm2:
            continue
        major = max(r.axis_major_length, 1.0) * px_nm
        minor = max(r.axis_minor_length, 1.0) * px_nm
        asp = major / minor
        if asp > rod_aspect:
            shape, eq, aspect = "rod", (1.5 * minor * minor * major) ** (1 / 3), asp
        else:
            fill = fp_min_rect_fill(r.coords.astype(float))
            if fill >= cube_fill:
                shape, eq = "cube", 1.24 * math.sqrt(area)
            else:
                shape, eq = "sphere", 1.128 * math.sqrt(area)
            aspect = 1.0
        y, x = r.centroid
        out.append({"x": float(x), "y": float(y), "eq_nm": float(eq), "aspect": float(aspect), "shape": shape})
    return out


def fp_to_stage_nm(x, y, n, px_nm, sx_nm, sy_nm):
    """Camera pixel -> specimen nm: undo the 84 deg rotation, mirror y, scale, add the start stage reading."""
    a = math.radians(ROT_DEG)
    u, v = x - n / 2, y - n / 2
    pu = u * math.cos(a) + v * math.sin(a)
    pv = -u * math.sin(a) + v * math.cos(a)
    return sx_nm + pu * px_nm, sy_nm - pv * px_nm



def run(microscope, region_nm, mag=8300, n=4096, exposure_s=8.0, intensity=0.8, defocus_um=-3.0, z_core=3.0,
        z_seed=4.0, close_nm=0.0, min_area_nm2=10.0, sig_nm=2.5, approach_nm=200.0, **_):
    t0 = time.time()
    m = microscope
    stage, focus = m.specimen.stage, m.optics.focusing.tem
    x0, y0, x1, y1 = [float(v) for v in region_nm]
    cx, cy = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    decisions = {}
    try:
        af = kit_autofocus(m)
        decisions["autofocus"] = {k: af.get(k) for k in ("ok", "defocus_m", "coma_t_mrad", "seconds")}
        lf = af.get("defocus_m")
    except Exception as e:
        decisions["autofocus"] = {"error": repr(e)[:160]}
        lf = None
    if lf is None:
        lf = float(focus.defocus)
    stage.absolute_move(StagePosition(x=(cx - approach_nm) * 1e-9, y=(cy - approach_nm) * 1e-9))
    stage.absolute_move(StagePosition(x=cx * 1e-9, y=cy * 1e-9))
    p = stage.position
    sx, sy = float(p.x) * 1e9, float(p.y) * 1e9
    kit_set_mag(m, mag, "SA")
    try:
        m.optics.unblank()
    except Exception:
        pass
    m.optics.intensity = intensity
    target = lf + defocus_um * 1e-6
    focus.defocus = target - 3e-7
    focus.defocus = target
    im, px_nm = fp_grab(m, n, exposure_s)
    objs = fp_segment(im, px_nm, z_core, z_seed, close_nm, 99.0, 0.88, min_area_nm2, sig_nm)
    count, inside = 0, []
    for o in objs:
        x, y = fp_to_stage_nm(o["x"], o["y"], n, px_nm, sx, sy)
        if x0 <= x <= x1 and y0 <= y <= y1:
            count += 1
    decisions.update(stage_nm=[round(sx, 1), round(sy, 1)], px_nm=round(px_nm, 4), frame_mean=round(float(im.mean()), 1),
                     n_objects=len(objs), count=count, seconds=round(time.time() - t0, 1))
    focus.defocus = lf - 3e-7
    focus.defocus = lf
    return {"count": int(count), "decisions": decisions}
