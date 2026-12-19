"""Validated Petar-style focus stacks for the S2 silk-paper tasks."""
import numpy as np

from acquisition import stacks


def silk_wds_mm(wd0_m, count, shift_um=0):
    """Include both endpoints, from 60 um above the nominal surface to the surface."""
    if count < 3:
        raise ValueError("Need at least three planes for a focus peak")
    return wd0_m * 1000 - (np.linspace(60, 0, count) - shift_um) * .001


def read(twin, key):
    code, value = twin.Get(key, 0)
    if code:
        raise RuntimeError(f"Get {key} returned {code}")
    return value


def write(twin, key, value):
    reply = twin.Set(key, value)
    code = reply[0] if isinstance(reply, (list, tuple)) else reply
    if code:
        raise RuntimeError(f"Set {key}={value} returned {code}")


def setup(s, detector="InLens"):
    if s.task not in ("S2-c", "S2-d"):
        raise ValueError("Expected S2-c or S2-d")
    if abs(read(s.twin, "AP_APERTURESIZE") * 1e6 - 20) > .1:
        write(s.twin, "DP_APERTURE", 0)
    return stacks.setup_s2(s, detector=detector, petar=True)


def grab(s, wd_mm, detector="InLens"):
    """Reset MAG on every WD change, including the grab used by score_s2."""
    sem, tasks = stacks._mlm3()
    t = s.twin
    task = tasks[s.task]
    mag = task["mag"]
    write(t, "AP_WD", float(wd_mm) * 1e-3)
    before = read(t, "AP_MAG")
    write(t, "AP_MAG", mag)

    def check():
        expected_px = 1003.4e6 / mag / 2048
        values = {}
        for key, target, tol in [
            ("AP_PIXEL_SIZE", expected_px * 1e-9, expected_px * 1e-11),
            ("AP_WD", wd_mm * 1e-3, 1e-8),
            ("AP_MAG", mag, 1),
            ("AP_ACTUALKV", task["eht_kv"] * 1000, 1),
            ("AP_APERTURESIZE", 20e-6, 1e-7),
        ]:
            actual = read(t, key)
            if not abs(actual - target) <= tol:
                raise RuntimeError(f"{key}: expected {target}, got {actual}")
            values[key] = actual
        if read(t, "DP_DETECTOR_TYPE") != detector:
            raise RuntimeError(f"Expected {detector}")
        return dict(wd_mm=values["AP_WD"] * 1000, pixel_nm=values["AP_PIXEL_SIZE"] * 1e9,
                    mag=values["AP_MAG"], before=before)

    check()
    frame = sem.grab(t)
    info = check()
    if frame.shape != (1536, 2048):
        raise RuntimeError(f"Unexpected frame shape {frame.shape}")
    return frame, info


def run(s, count, params=None, shift_um=0, detector="InLens"):
    """Return reconstructed maps, metadata, raw images and the readback log. Zero uses Petar's range."""
    from reconstruction.s2 import reconstruct
    wd0 = setup(s, detector)
    wds = stacks.petar_wds_mm(s.task, wd0) if count == 0 else silk_wds_mm(wd0, count, shift_um)
    frames, log = [], []
    t0 = s.clock_s
    for wd in wds:
        frame, info = grab(s, wd, detector)
        frames.append(frame)
        log.append(info)
    meta = stacks._meta(s, s.task, frames, [i["wd_mm"] for i in log], t0, detector)
    meta["pixel_nm"] = log[0]["pixel_nm"]
    code, x, y, z, *_ = s.twin.GetStagePosition()
    if code:
        raise RuntimeError(f"GetStagePosition returned {code}")
    for entry in meta["frames"]:
        entry["stage_mm"] = [x * 1000, y * 1000, z * 1000]
    result = reconstruct(frames, meta, params)
    _, final = grab(s, float(np.median(result["focus_wd_mm"])), detector)
    return result, meta, frames, dict(stack=log, final=final, wd0_mm=wd0 * 1000)
