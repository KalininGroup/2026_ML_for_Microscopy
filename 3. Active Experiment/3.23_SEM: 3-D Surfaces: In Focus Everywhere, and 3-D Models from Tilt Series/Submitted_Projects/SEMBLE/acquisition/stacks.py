"""Acquisition helpers: focus stacks and tilt series, saved in the frame-set format of INTERFACES.md.

Needs MLM3_Challenges and EDMORE next to this repo (see CONTEXT.md). Set EDMORE if it is elsewhere.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np

# S2 depth of field in um for the 20 um aperture (spec table). The aperture must stay at 20 um or larger.
DOF_UM = {"S2-a": 4.0, "S2-b": 2.0, "S2-c": 33.0, "S2-d": 7.0}
# Prior height range (um, relative to WD0) that a stack search starts from, per specimen. It is wide on purpose:
# the harness hides a WD read-back offset (about 4 um on seed 3), so the true focus range can sit outside the
# nominal relief. adaptive_focus_stack narrows the range from the images.
HEIGHTS_UM = {"tin_balls": (-14.0, 14.0), "paper": (-12.0, 72.0)}


def _mlm3():
    """Import mlm3.sem from the MLM3_Challenges folder next to this repo (or $MLM3)."""
    here = Path(__file__).resolve().parents[1]
    root = Path(os.environ.get("MLM3", here.parent / "MLM3_Challenges"))
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    os.environ.setdefault("EDMORE", str(here.parent / "EDMORE"))
    import mlm3.sem as sem
    from mlm3.sem.score import S2_TASKS
    return sem, S2_TASKS


# Petar's stacks (Drive: dataset_prelim and images_S2-bcd, docs/EXPERIMENTS.md): the highest point, the lowest point and the
# WD step in um, per task, exactly as he acquired them. S2-a: 6 frames at 0.5 x the measured depth of field (5.57 um).
# Detector brightness and contrast 46 for S2-a (default 50/50 clipped 10.6% of the pixels, 46/46 clips 1.2%).
# The S2-a range was read off seed 3 (top of the balls +12 um): check it on other practice seeds before trusting it.
S2_APERTURE_UM = 20.0      # the smallest aperture the task allows, and the largest depth of field among those
PETAR_STACK = {
    "S2-a": {"top_um": 12.0, "bottom_um": -1.9332, "step_um": 2.7866, "brightness": 46.0, "contrast": 46.0},
    "S2-b": {"top_um": 8.0, "bottom_um": -2.0, "step_um": 1.0},
    "S2-c": {"top_um": 68.0, "bottom_um": -12.0, "step_um": 10.0},
    "S2-d": {"top_um": 72.0, "bottom_um": -10.0, "step_um": 3.9},
}


def petar_wds_mm(task, wd0_m):
    """WD list (mm), highest point first, of Petar's stack for this task."""
    p = PETAR_STACK[task]
    n = int(np.floor((p["top_um"] - p["bottom_um"]) / p["step_um"] + 0.05)) + 1     # the last frame reaches the bottom
    heights = p["top_um"] - p["step_um"] * np.arange(n)
    return [float((wd0_m - h * 1e-6) * 1e3) for h in heights]


def plan_wds_mm(task, wd0_m, step_factor=1.0, heights_um=None):
    """WD list (mm), highest point first. One step is step_factor x the depth of field.

    step_factor 1.0 keeps every pixel within half a depth of field of some frame. Smaller is safer and slower.
    """
    sem, S2_TASKS = _mlm3()
    spec = S2_TASKS[task]["specimen"]
    low, high = heights_um or HEIGHTS_UM[spec]
    top, bottom = max(low, high), min(low, high)
    step = max(1.0, DOF_UM[task] * step_factor)
    n = int(np.ceil((top - bottom) / step)) + 1
    heights = top - step * np.arange(n)
    return [float((wd0_m - h * 1e-6) * 1e3) for h in heights]


def sharpness(frame, window=25):
    """Local focus measure of one frame: Laplacian energy at pixel scale, averaged over a window and divided by the
    local mean (so bright and dark material count the same). Larger is sharper."""
    from scipy.ndimage import laplace, uniform_filter
    f = np.asarray(frame, dtype=np.float32)
    return uniform_filter(laplace(uniform_filter(f, 2)) ** 2, window) / (uniform_filter(f, 25) + 1)


def adaptive_focus_stack(s, task=None, step_factor=1.0, coarse_factor=1.5, min_ratio=1.5, detector="InLens"):
    """Focus stack whose range is found from the images, in two passes.

    1. Coarse pass: frames every coarse_factor x DOF over the prior range (HEIGHTS_UM), highest point first.
    2. Take the pixels where one frame clearly beats the others (best / median sharpness >= min_ratio), find the WD
       range where they peak (2nd to 98th percentile), pad it by one DOF, and fill it with frames so that no gap
       is wider than step_factor x DOF. Frames already taken are reused.

    Returns (frames, meta) sorted by WD, longest WD (lowest surface) last. The scored field is not grabbed here.
    """
    task = task or s.task
    sem, S2_TASKS = _mlm3()
    dof_mm = DOF_UM[task] * 1e-3
    wd0 = float(s.twin.Get("AP_WD", 0)[1])
    low, high = HEIGHTS_UM[S2_TASKS[task]["specimen"]]
    top, bottom = max(low, high), min(low, high)
    t0 = s.clock_s
    taken = {}                                   # WD (mm) -> frame

    def grab_at(wd_mm):
        s.twin.Set("AP_WD", wd_mm * 1e-3)
        taken[round(wd_mm, 6)] = np.asarray(sem.grab(s.twin), dtype=np.uint8)

    lo_wd, hi_wd = (wd0 * 1e3 - top * 1e-3), (wd0 * 1e3 - bottom * 1e-3)      # mm; top of the relief = smallest WD
    for wd in np.arange(lo_wd, hi_wd + 1e-9, dof_mm * coarse_factor):
        grab_at(float(wd))

    wds = np.array(sorted(taken))
    sh = np.array([sharpness(taken[round(w, 6)]) for w in wds], dtype=np.float32)
    ratio = sh.max(0) / (np.median(sh, 0) + 1e-9)
    sure = ratio >= min_ratio
    if sure.sum() > 1000:
        peak = wds[np.argmax(sh, 0)][sure]
        a, b = np.percentile(peak, [2, 98])
        a, b = max(a - dof_mm, lo_wd), min(b + dof_mm, hi_wd)
    else:                                        # nothing clear: keep the whole prior range
        a, b = lo_wd, hi_wd
    for wd in np.arange(a, b + 1e-9, dof_mm * step_factor):
        have = np.array(sorted(taken))
        if np.min(np.abs(have - wd)) > 0.4 * dof_mm * step_factor:
            grab_at(float(wd))

    order = sorted(taken)
    frames = [taken[w] for w in order]
    return frames, _meta(s, task, frames, order, t0, detector)


DETECTORS = ("InLens", "SE2")        # the two detectors a focus stack can use ("both" = one stack of each)


def set_detector(s, detector):
    """Switch the detector (InLens = secondary electrons with material and edge contrast, SE2 = Everhart-Thornley,
    more topography). Costs about 0.5 s of instrument time."""
    if detector not in DETECTORS:
        raise ValueError("detector must be one of %s" % (DETECTORS,))
    s.twin.Set("DP_DETECTOR_TYPE", detector)


def refocus_stack(s, meta, detector):
    """Re-acquire a stack at the working distances of an earlier one (meta) with another detector. Skips the coarse
    range search, so it costs one frame per WD and the detector switch."""
    sem, _ = _mlm3()
    set_detector(s, detector)
    t0 = s.clock_s
    frames = []
    for e in meta["frames"]:
        s.twin.Set("AP_WD", e["wd_mm"] * 1e-3)
        frames.append(np.asarray(sem.grab(s.twin), dtype=np.uint8))
    new = _meta(s, meta["task"], frames, [e["wd_mm"] for e in meta["frames"]], t0, detector)
    return frames, new


def _meta(s, task, frames, wd_list_mm, t0, detector="InLens"):
    sem, S2_TASKS = _mlm3()
    T = S2_TASKS[task]
    h, w = frames[0].shape
    entries = [{"file": "frames/%03d.png" % i, "wd_mm": float(wd), "tilt_deg": 0.0, "rot_deg": 0.0,
                "stage_mm": [float(v) for v in _stage_mm(s)]} for i, wd in enumerate(wd_list_mm)]
    return {
        "kind": "focus_stack", "task": task, "seed": int(s.seed), "kv": float(T["eht_kv"]),
        "mag": float(T["mag"]), "pixel_nm": 1003.4e6 / T["mag"] / w, "detector": detector,
        "aperture_um": 20, "image_size": [int(w), int(h)],
        "instrument_time_s": float(s.clock_s - t0), "frames": entries,
    }


def setup_s2(s, detector="InLens", petar=False):
    """Put the session at the task's imaging settings. Returns WD0 in m (near the stub surface).
    petar=True also sets the detector brightness and contrast Petar found (PETAR_STACK), where he found one."""
    sem, S2_TASKS = _mlm3()
    T = S2_TASKS[s.task]
    if petar:
        for key, name in (("brightness", "AP_BRIGHTNESS"), ("contrast", "AP_CONTRAST")):
            if key in PETAR_STACK.get(s.task, {}):
                s.twin.Set(name, PETAR_STACK[s.task][key])
    # The session does not reset the aperture: on a shared twin it is whatever the last user left (60 um after an
    # S3 run puts no pixel in focus, below 20 um scores 0). S2 is recorded with the 20 um aperture.
    apertures = [float(a) for a in sem.CAL["apertures_um"]]
    if abs(float(s.twin.Get("AP_APERTURESIZE", 0)[1]) * 1e6 - S2_APERTURE_UM) > 0.5:
        s.twin.Set("DP_APERTURE", apertures.index(S2_APERTURE_UM))
    store = ["1024 * 768", "512 * 384", "2048 * 1536"][T["store"]]
    s.twin.Set("DP_IMAGE_STORE", store)
    s.twin.Set("AP_MAG", T["mag"])
    s.twin.Execute("CMD_SCANRATE5")
    set_detector(s, detector)
    return float(s.twin.Get("AP_WD", 0)[1])


def focus_stack(s, wd_list_mm, detector="InLens"):
    """Grab one frame at each working distance. Returns (frames, meta) as in INTERFACES.md."""
    sem, S2_TASKS = _mlm3()
    t0 = s.clock_s
    frames = []
    for wd_mm in wd_list_mm:
        s.twin.Set("AP_WD", wd_mm * 1e-3)
        frames.append(np.asarray(sem.grab(s.twin), dtype=np.uint8))
    return frames, _meta(s, s.task, frames, list(wd_list_mm), t0, detector)


def tilt_series(s, views):
    """Placeholder for S3. views = [(tilt_deg, rot_deg), ...]. Not built yet."""
    raise NotImplementedError("S3 acquisition comes after the S2 baseline is scored")


def _stage_mm(s):
    try:
        pos = s.twin.GetStagePosition()
        return [float(v) * (1e3 if abs(float(v)) < 1.0 else 1.0) for v in pos[:3]]
    except Exception:
        return [0.0, 0.0, 0.0]


def save_set(frames, meta, folder):
    from PIL import Image
    folder = Path(folder)
    (folder / "frames").mkdir(parents=True, exist_ok=True)
    for f, e in zip(frames, meta["frames"]):
        Image.fromarray(np.asarray(f, dtype=np.uint8)).save(folder / e["file"])
    (folder / "meta.json").write_text(json.dumps(meta, indent=2))


def load_set(folder):
    from PIL import Image
    folder = Path(folder)
    meta = json.loads((folder / "meta.json").read_text())
    frames = [np.array(Image.open(folder / e["file"])) for e in meta["frames"]]
    return frames, meta
