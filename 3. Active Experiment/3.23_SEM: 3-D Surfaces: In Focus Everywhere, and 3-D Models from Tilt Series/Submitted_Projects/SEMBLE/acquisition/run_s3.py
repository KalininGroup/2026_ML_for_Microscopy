"""S3: record a tilt series on a session and turn it into a 3-D model with reconstruction/s3.py.

For every view (tilt, rotation) the stage tilts and rotates about the centre of the stub, so the region moves and
its working distance changes. session.goto_region re-centres the region and sets the expected working distance;
a short sweep of small frames then finds the real focus at that view, and the focus stack is taken around it.

Only SmartSEM calls on session.twin and the mlm3 helpers are used, so this runs unchanged on the twin (option A)
and on the harness (option B).

What the analysis uses today: reconstruction.s3 builds the model from the focus stack of the view nearest to zero
tilt. The tilted views are recorded and saved with their geometry (ready for a stereo method), they do not change
the model yet.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import laplace, uniform_filter

from acquisition import stacks
from reconstruction import s3

# Rough relief (um above the stub surface) per task, from the specimen table of the challenge README.
RELIEF_UM = {"S3-a": 0.6, "S3-b": 10.0, "S3-c": 6.0, "S3-d": 1.2}
TILT_RANGE_DEG = (-4.0, 70.0)           # the stage's tilt range (challenge brief)

DEFAULTS = {
    "kv": 5.0,                          # high tension (kV); the task does not fix one
    "views": "0:0,30:0,60:0,45:90",     # tilt:rotation in degrees; the first view should be the top view
    "n_focus": 9,                       # frames of the focus stack of the view nearest to zero tilt
    "n_focus_tilted": 3,                # frames per tilted view
    "store": "1024 * 768",              # frame size
    "field_factor": 1.3,                # field width / region width
    "aperture_um": 60.0,                # a large aperture gives a small depth of field, so sharper heights
    "detector": "InLens",
    "refocus": True,                    # find the focus again at every view
    "n_coarse": 7,                      # small frames of the focus search
    "margin_um": 8.0,                   # focus search range beyond the relief, both sides
    "relief_um": 0.0,                   # 0: the task's default (RELIEF_UM)
}


def parse_views(text) -> list:
    """"0:0,30:0,45:90" -> [(0.0, 0.0), (30.0, 0.0), (45.0, 90.0)]. Raises ValueError with a plain message."""
    views = []
    for part in [p.strip() for p in str(text).replace(";", ",").split(",") if p.strip()]:
        bits = part.split(":")
        try:
            tilt, rot = float(bits[0]), float(bits[1]) if len(bits) > 1 else 0.0
        except ValueError:
            raise ValueError("view '%s' is not tilt:rotation in degrees (for example 30:0)" % part)
        if len(bits) > 2 or not TILT_RANGE_DEG[0] <= tilt <= TILT_RANGE_DEG[1]:
            raise ValueError("view '%s': the stage tilts from %g to %g degrees" % (part, *TILT_RANGE_DEG))
        views.append((tilt, rot % 360.0))
    if not views:
        raise ValueError("no views given: list them as tilt:rotation, for example 0:0,30:0,60:0")
    if len(set(views)) != len(views):
        raise ValueError("a view is listed twice")
    return views


def _sharpness(img, window=7):
    f = uniform_filter(np.asarray(img, float), 2)
    return float(np.mean(uniform_filter(laplace(f) ** 2, window) / (uniform_filter(f, window) + 1.0)))


def _peak(values, xs):
    """x of the maximum of values(xs), refined by a parabola through the three points around it."""
    k = int(np.clip(np.argmax(values), 1, len(values) - 2))
    a, b, c = values[k - 1], values[k], values[k + 1]
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den < 0 else 0.0
    return float(xs[k] + np.clip(off, -1, 1) * (xs[1] - xs[0]))


def planned_frames(p: dict) -> int:
    views = parse_views(p["views"])
    top = min(range(len(views)), key=lambda i: (abs(views[i][0]), views[i][1]))
    n = sum(int(p["n_focus"]) if i == top else int(p["n_focus_tilted"]) for i in range(len(views)))
    return n + (int(p["n_coarse"]) * len(views) if p["refocus"] else int(p["n_coarse"]))


def acquire(s, params: dict | None = None, note=None, progress=None):
    """Record the tilt series. Returns (frames, meta): meta is a frame set of INTERFACES.md, kind tilt_series,
    with pixel_um, angle_deg and per frame wd_mm, tilt_deg, rot_deg, stage_mm and height_um (the focus height of
    the frame above the stub surface). note(event, **fields) and progress(step, planned) are optional callbacks."""
    sem, _ = stacks._mlm3()
    from mlm3.sem import CAL, grab, image_angle_deg, set_kv
    from mlm3.sem.score import S3_TASKS
    p = {**DEFAULTS, **(params or {})}
    note = note or (lambda *a, **k: None)
    progress = progress or (lambda *a, **k: None)
    views = parse_views(p["views"])
    top = min(range(len(views)), key=lambda i: (abs(views[i][0]), views[i][1]))
    if int(p["n_focus"]) < 3:
        raise ValueError("n_focus must be at least 3: the height comes from the focus stack of the top view")
    if int(p["n_focus_tilted"]) < 1 or int(p["n_coarse"]) < 3:
        raise ValueError("n_focus_tilted must be at least 1 and n_coarse at least 3")
    twin = s.twin
    roi = float(S3_TASKS[s.task]["roi_um"])
    relief = float(p["relief_um"]) or RELIEF_UM.get(s.task, 5.0)
    total = planned_frames(p)
    progress("setting up the microscope", total)

    kv_now = float(twin.Get("AP_ACTUALKV", 0)[1]) / 1e3
    if abs(kv_now - float(p["kv"])) > 0.05:
        set_kv(twin, float(p["kv"]))
    ap = list(CAL["apertures_um"])
    twin.Set("DP_APERTURE", ap.index(min(ap, key=lambda a: abs(a - float(p["aperture_um"])))))
    twin.Set("AP_MAG", 1003.4e-3 / (float(p["field_factor"]) * roi * 1e-6))
    twin.Execute("CMD_SCANRATE5")
    twin.Set("DP_DETECTOR_TYPE", str(p["detector"]))
    s.goto_region(0)                                    # fixes the reference WD (stub surface at the pivot)
    wd_ref = float(s.wd0_m)

    h_c = np.linspace(relief + float(p["margin_um"]), -float(p["margin_um"]), int(p["n_coarse"]))
    pad = 0.2 * relief
    frames, entries, h0 = [], [], None
    order = [top] + [i for i in range(len(views)) if i != top]      # the top view first: its focus seeds the others
    for n_view, vi in enumerate(order):
        tilt, rot = views[vi]
        label = "view %d of %d (tilt %g, rotation %g)" % (n_view + 1, len(views), tilt, rot)
        progress("moving to " + label, total)
        rise = float(s.goto_region(tilt, rot))          # re-centre: the region moved and rose with the tilt
        wd_view = wd_ref - rise * 1e-6                  # WD of the stub surface under the region at this view
        if p["refocus"] or h0 is None:
            progress("focusing at " + label, total)
            twin.Set("DP_IMAGE_STORE", "512 * 384")
            sh = []
            for h in h_c:
                twin.Set("AP_WD", wd_view - h * 1e-6)
                sh.append(_sharpness(grab(twin)))
            h0 = _peak(np.array(sh)[::-1], h_c[::-1])
            note("focus", tilt_deg=tilt, rot_deg=rot, rise_um=rise, height_um=h0, sharpness=sh)
        n = int(p["n_focus"]) if vi == top else int(p["n_focus_tilted"])
        h_f = np.linspace(h0 + relief + pad, h0 - 0.5 * relief - pad, n) if n > 1 else np.array([h0 + 0.25 * relief])
        progress("recording " + label, total)
        twin.Set("DP_IMAGE_STORE", str(p["store"]))
        stage = stacks._stage_mm(s)
        for h in h_f:
            wd = wd_view - float(h) * 1e-6
            twin.Set("AP_WD", wd)
            frames.append(np.asarray(grab(twin), dtype=np.uint8))
            entries.append({"file": "frames/%03d.png" % (len(frames) - 1), "wd_mm": wd * 1e3, "tilt_deg": tilt,
                            "rot_deg": rot, "stage_mm": stage, "height_um": float(h), "rise_um": rise})
    pixel_um = float(twin.Get("AP_PIXEL_SIZE", 0)[1]) * 1e6
    H, W = frames[0].shape
    meta = {"kind": "tilt_series", "task": s.task, "seed": int(s.seed), "kv": float(p["kv"]),
            "mag": float(twin.Get("AP_MAG", 0)[1]), "pixel_nm": pixel_um * 1e3, "pixel_um": pixel_um,
            "detector": str(p["detector"]), "aperture_um": float(twin.Get("AP_APERTURESIZE", 0)[1]) * 1e6,
            "image_size": [W, H], "angle_deg": float(image_angle_deg(twin)), "roi_um": list(s.roi_um or []),
            "roi_size_um": roi, "views": [list(v) for v in views], "instrument_time_s": float(s.clock_s),
            "frames": entries}
    return frames, meta


def run(s, out_path, params: dict | None = None, note=None, progress=None):
    """Acquire the tilt series and write the model (PLY, um, region frame) to out_path. Returns meta."""
    frames, meta = acquire(s, params, note, progress)
    (progress or (lambda *a, **k: None))("building the 3D model", None)
    s3.reconstruct(frames, meta, str(out_path))
    meta["instrument_time_s"] = float(s.clock_s)
    return meta
