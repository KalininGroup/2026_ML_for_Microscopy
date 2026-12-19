"""find_particles v3 = v2 + camera->stage mapping refitted 17 Dec 01:25 (83.72 deg, scale 0.9986, residual 1.3 nm on
3326 detection/true pairs, seeds 1004/1009/1007; 84 deg left ~5 nm per um off-centre, 16 nm at 3 um, beyond the
0.5 d + 5 nm tolerance of 10-30 nm particles). v1 (hand-built from a teammate audit, 16 Dec).

1. Prerequisites: kit_autofocus (runs the validated C2 -> eucentric -> autofocus; lens at focus, beam tilt coma-free).
   The stage READING is taken at the very start: the bench checks positions against the reading prepare() saved.
2. ONE frame, NO x/y move: every stage move reaches the picture at a hidden scale 0.84 +- 0.12 that the readback does
   not report (twin audit), so tiling with stage moves misplaces whole tiles by hundreds of nm. At 8300x a 4096 px frame
   (1.75 nm/px, 7.1 um) covers the whole +-3 um search square. Spread beam (intensity 0.8: corners lit), lens at
   focus - 5 um (dark core + light Fresnel brim), 8 s exposure (frame time ~30 s whatever the exposure).
3. Detection: dark core only (z < -2.5 MAD with a seed < -4, 6 nm closing, holes filled): sizes within ~3 % without a
   factor; segmenting |deviation| (core + brim) inflated sizes ~37 % (old skill: SIZE_FACTOR 1.25).
4. The bench's own measures: equivalent diameter rod (1.5 d^2 L)^(1/3), cube 1.24 sqrt(area), sphere 1.128 sqrt(area);
   aspect L/d for rods, 1 for cubes and spheres. Cube vs sphere: fill of the smallest bounding rectangle (square ~1,
   disc pi/4).
5. Mapping (audited on 404 matched particles at 8300x, residual 6 nm): camera rotated 84 deg and mirrored in y relative
   to the stage, metadata pixel size. Position = start stage reading + rotated pixel offset from the frame centre.
"""
import math
import time

import numpy as np
from scipy import ndimage
from skimage import measure, morphology
from autoscript_tem_microscope_client.enumerations import CameraType
from skillkit import kit_autofocus, kit_set_mag

SKILL = {
    "name": "find_particles",
    "task": "find_particles",
    "instrument": "TEM",
    "description": "Particles by size and aspect within +-3 um of the start: kit_autofocus, one 4096 px frame at 8300x "
                   "and focus - 5 um (no stage move), dark-core segmentation, bench equivalent diameter and aspect.",
    "parameters": {"size_nm": "[min, max] equivalent diameter", "aspect": "[min, max] length/width",
                   "mag": 8300, "n": 4096, "exposure_s": 8.0, "intensity": 0.8, "defocus_um": -5.0,
                   "z_core": 2.5, "z_seed": 4.0, "close_nm": 6.0, "rod_aspect": 2.0, "cube_fill": 0.88},
}

ROT_DEG = 83.72                     # camera vs stage axes (and the image y axis is mirrored), fitted 17 Dec
MAP_SCALE = 0.9986                  # metadata pixel size correction, fitted 17 Dec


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


def fp_segment(im, px_nm, z_core=2.5, z_seed=4.0, close_nm=6.0, rod_aspect=2.0, cube_fill=0.88, min_area_nm2=40.0):
    """Dark-core objects: list of dicts x, y (px), eq_nm, aspect, shape."""
    bg = ndimage.gaussian_filter(im, 150.0 / px_nm)
    sm = ndimage.gaussian_filter(im, max(0.7, 1.5 / px_nm))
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
    k = px_nm * MAP_SCALE
    return sx_nm + pu * k, sy_nm - pv * k


def run(microscope, size_nm=(10, 30), aspect=(1.0, 1.6), radius_nm=3000.0, mag=8300, n=4096, exposure_s=8.0,
        intensity=0.8, defocus_um=-5.0, z_core=2.5, z_seed=4.0, close_nm=6.0, rod_aspect=2.0, cube_fill=0.88, **_):
    t0 = time.time()
    m = microscope
    stage, focus = m.specimen.stage, m.optics.focusing.tem
    p0 = stage.position
    sx0, sy0 = float(p0.x) * 1e9, float(p0.y) * 1e9           # the reading prepare() saved: the check's frame
    decisions = {"start_nm": [round(sx0, 1), round(sy0, 1)]}
    try:
        af = kit_autofocus(m)
        decisions["autofocus"] = {k: af.get(k) for k in ("ok", "defocus_m", "coma_t_mrad", "seconds")}
        lf = af.get("defocus_m")
    except Exception as e:
        decisions["autofocus"] = {"error": repr(e)[:160]}
        lf = None
    if lf is None:
        lf = float(focus.defocus)
    p1 = stage.position
    decisions["xy_moved_nm"] = round(math.hypot(float(p1.x) * 1e9 - sx0, float(p1.y) * 1e9 - sy0), 1)
    kit_set_mag(m, mag, "SA")
    try:
        m.optics.unblank()
    except Exception:
        pass
    m.optics.intensity = intensity
    target = lf + defocus_um * 1e-6
    focus.defocus = target - 3e-7                             # approach from below
    focus.defocus = target
    pf = stage.position
    sxf, syf = float(pf.x) * 1e9, float(pf.y) * 1e9
    im, px_nm = fp_grab(m, n, exposure_s)
    decisions.update(px_nm=round(px_nm, 4), frame_mean=round(float(im.mean()), 1))
    objs = fp_segment(im, px_nm, z_core, z_seed, close_nm, rod_aspect, cube_fill)
    found, shapes = [], {"rod": 0, "cube": 0, "sphere": 0}
    for o in objs:
        shapes[o["shape"]] += 1
        if not (size_nm[0] <= o["eq_nm"] <= size_nm[1] and aspect[0] <= o["aspect"] <= aspect[1]):
            continue
        x, y = fp_to_stage_nm(o["x"], o["y"], n, px_nm, sxf, syf)      # frame centre = reading at the frame
        if abs(x - sx0) <= radius_nm and abs(y - sy0) <= radius_nm:
            found.append([round(x, 1), round(y, 1)])
    decisions.update(n_objects=len(objs), shapes=shapes, n_found=len(found))
    focus.defocus = lf - 3e-7                                 # leave the lens at focus for the next skill
    focus.defocus = lf
    decisions["seconds"] = round(time.time() - t0, 1)
    return {"positions_nm": found, "n_found": len(found), "decisions": decisions}
