"""Scored S2 entry point: acquire a focus stack, reconstruct, return what score_s2 needs.

Usage (from the repo root):
    python -m acquisition.run_s2 S2-a 3 harness
"""
import sys
import time
from pathlib import Path

import numpy as np

from acquisition import stacks

# Fusion settings found on practice seed 3 (docs/EXPERIMENTS.md): (focus window px, median px, confidence smoothing).
# Tin balls (fine detail, small relief) like a small window and confidence-weighted smoothing. Silk paper (relief
# far above the depth of field) needs large windows: the focus signal is weak and noisy there.
FUSE = {"S2-a": (25, 15, (10, 3)), "S2-b": (25, 15, (10, 3)), "S2-c": (61, 61, None), "S2-d": (61, 61, None)}


def baseline_reconstruct(frames, meta, window=None, median=None, conf=None, frames_alt=None):
    """Sharpest frame per pixel, with a median filter on the frame index and optional confidence-weighted smoothing.
    Same contract as reconstruction/s2.py. Used until that module exists.

    frames_alt: a second stack at the same working distances (other detector). Its sharpness is added to the first,
    so both detectors vote on the focus. The delivered image still comes from frames."""
    import cv2
    from scipy.ndimage import gaussian_filter
    w0, m0, c0 = FUSE.get(meta.get("task"), (25, 15, (10, 3)))
    window, median = window or w0, median or m0
    conf = c0 if conf is None else (conf or None)
    wds = np.array([e["wd_mm"] for e in meta["frames"]]) * 1e-3                    # m
    sh = np.array([stacks.sharpness(f, window) for f in frames], dtype=np.float32)
    if frames_alt is not None:
        sh = sh + np.array([stacks.sharpness(f, window) for f in frames_alt], dtype=np.float32)
    k = np.argmax(sh, 0).astype(np.uint8)
    ratio = sh.max(0) / (np.median(sh, 0) + 1e-9)
    if median > 1:
        k = cv2.medianBlur(k, median)
    wd = wds[k].astype(np.float64)
    if conf:
        sigma, power = conf
        wg = np.clip(ratio - 1.0, 0, None) ** power
        wd = gaussian_filter(wd * wg, sigma) / (gaussian_filter(wg, sigma) + 1e-12)
    near = np.abs(wd[..., None] - wds).argmin(-1)                                  # the frame each pixel is taken from
    stack = np.array(frames)
    image = np.take_along_axis(stack, near[None], 0)[0]
    wd_ref = float(np.median(wds))
    return {"image": image.astype(np.uint8), "focus_wd_mm": (wds[near] * 1e3).astype(np.float32),
            "height_um": ((wd_ref - wd) * 1e6).astype(np.float32)}


def _plain_fusion(frames, meta):
    """Sharpest frame per pixel, the working distance of that frame is the height. The first baseline."""
    from scipy.ndimage import laplace, median_filter, uniform_filter
    stack = np.array([f.astype(float) for f in frames])
    sharp = np.array([uniform_filter(laplace(uniform_filter(f, 2)) ** 2, 25) / (uniform_filter(f, 25) + 1)
                      for f in stack])
    k = median_filter(np.argmax(sharp, axis=0), 15)
    wds = np.array([e["wd_mm"] for e in meta["frames"]])
    wd_px = wds[k]
    return {"image": np.take_along_axis(stack, k[None], 0)[0].astype(np.uint8),
            "focus_wd_mm": wd_px.astype(np.float32),
            "height_um": ((np.median(wds) - wd_px) * 1e3).astype(np.float32)}


def _reconstruct(frames, meta, params=None, method="auto"):
    """method "plain": the first baseline (_plain_fusion), kept so its score stays comparable.
    method "fusion": baseline_reconstruct above (adaptive window, confidence smoothing).
    method "auto": reconstruction/s2.py when it exists, else baseline_reconstruct."""
    if method == "plain":
        return _plain_fusion(frames, meta)
    if method != "fusion":
        try:
            from reconstruction.s2 import reconstruct
            return reconstruct(frames, meta, params)
        except ImportError:
            pass
    return baseline_reconstruct(frames, meta)


def run(s, step_factor=1.0, adaptive=True, save_to=None, detector="InLens", params=None, method="auto", petar_stack=False):
    """Acquire, reconstruct, and leave the scored field as the last grabbed frame.

    detector: "InLens", "SE2" or "both". "both" takes the InLens stack, then an SE2 stack at the same working
    distances (instrument time about doubles), reconstructs each alone and fused (both vote on the focus).

    Returns (result, meta). result has image, focus_wd_mm and height_um (see INTERFACES.md). With "both", result is
    the fused map and result["by_detector"] holds {"InLens": ..., "SE2": ..., "fused": ...}; meta["detector"] is
    "both" and meta["stacks"] has the meta of each stack.
    petar_stack: use Petar's stack for the task (stacks.PETAR_STACK) instead of planning one; step_factor and adaptive are then ignored.
    Score it with: score_s2(s, result["height_um"], result["focus_wd_mm"])
    """
    sem, _ = stacks._mlm3()
    first = "InLens" if detector == "both" else detector
    wd0 = stacks.setup_s2(s, first, petar=petar_stack)
    if petar_stack:                                      # Petar's fixed stack: his range, step and detector settings
        frames, meta = stacks.focus_stack(s, stacks.petar_wds_mm(s.task, wd0), first)
    elif adaptive:
        frames, meta = stacks.adaptive_focus_stack(s, step_factor=step_factor, detector=first)
    else:
        frames, meta = stacks.focus_stack(s, stacks.plan_wds_mm(s.task, wd0, step_factor), first)
    if detector == "both":
        frames2, meta2 = stacks.refocus_stack(s, meta, "SE2")
        parts = {"InLens": _reconstruct(frames, meta, params, method), "SE2": _reconstruct(frames2, meta2, params, method)}
        parts["fused"] = baseline_reconstruct(frames, meta, frames_alt=frames2)
        result = dict(parts["fused"], by_detector=parts)
        if save_to:
            stacks.save_set(frames, meta, Path(save_to) / "InLens")
            stacks.save_set(frames2, meta2, Path(save_to) / "SE2")
        meta = dict(meta, detector="both", stacks={"InLens": meta, "SE2": meta2})
        stacks.set_detector(s, "InLens")                  # the scored frame is grabbed with the main detector
    else:
        if save_to:
            stacks.save_set(frames, meta, save_to)
        result = _reconstruct(frames, meta, params, method)
    # the scored frame is the last grabbed one: grab it at the task setting, at the median WD
    s.twin.Set("AP_WD", float(np.median(result["focus_wd_mm"])) * 1e-3)
    sem.grab(s.twin)
    meta["instrument_time_s"] = float(s.clock_s)
    return result, meta


if __name__ == "__main__":
    task = sys.argv[1] if len(sys.argv) > 1 else "S2-a"
    seed = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    prefer = sys.argv[3] if len(sys.argv) > 3 else "harness"
    detector = sys.argv[4] if len(sys.argv) > 4 else "InLens"          # InLens, SE2 or both
    sem, _ = stacks._mlm3()
    from mlm3.sem.score import score_s2
    s = sem.open_session(task, seed, prefer=prefer)
    t0 = time.time()
    result, meta = run(s, detector=detector)
    print("%s: %d frames, instrument time %.0f s, wall %.0f s" % (detector, len(meta["frames"]),
                                                                  meta["instrument_time_s"], time.time() - t0))
    print(score_s2(s, result["height_um"], result["focus_wd_mm"]))
    if detector == "both":                    # what each map alone would give (same scored frame, no extra time)
        for name, r in result["by_detector"].items():
            sc = score_s2(s, r["height_um"], r["focus_wd_mm"])
            print("  %-6s in focus %.3f, height RMS %.0f nm" % (name, sc["in_focus_fraction"], sc["height_rms_nm"]))
