"""3.23 test 1: separate sphere fitting from focus selection on identical frames.
One acquisition per (task, seed) with the final tool (same frames, same instrument time). From that one stack:
  heights: sphere  = plane + resting-sphere relief (the submitted map)
           dff     = depth from focus (window 31, Gaussian peak interpolation; the input to the plane fit)
           plane   = the fitted substrate plane alone (no balls)
  focus:   nearest = per pixel, the recorded frame nearest the sphere height (the submitted choice)
           sharp   = per pixel, the sharpest recorded frame (focus measure, median 9; the fusion step)
           dffnear = per pixel, the frame nearest the DFF height
Every height x focus pair is scored with the official score_s2 on the same session (same clock, same last frame).
Run: python ablate.py S2-a,S2-b 1,2,3,4,5   -> ablate.json"""
import sys, time, json, numpy as np
from envsem import *
from scipy import ndimage as ndi
from mlm3.sem import open_session
from mlm3.sem.score import score_s2, S2_TASKS
from s2_tool import S2Tool
from spheres import fuse, segment, disks, render
from dff import depth
from eval_s2 import dof_um


def stack_and_maps(tool, WD0):
    """run_tin's steps, unchanged, but keeping the intermediates."""
    T = tool.T
    tool.tw.Set("AP_MAG", T["mag"])
    h_sub, _, _ = tool.coarse(WD0, -12.0, 20.0, max(1.0, tool.dof / 1.5))
    step = max(0.4, tool.step_frac * tool.dof)
    hs = [h_sub - step, h_sub, h_sub + step]
    frames = [tool.frame(WD0 - h * 1e-6) for h in hs]
    m, t = segment(frames[1]); ds = disks(segment(frames[1], thr=0.85 * t)[0])
    top = h_sub + 1.05 * float(render(frames[1].shape, ds, tool.px_um, lambda y, x: 0 * y).max())
    while hs[-1] < top - 0.5 * step:
        hs.append(hs[-1] + step); frames.append(tool.frame(WD0 - hs[-1] * 1e-6))
    hs = np.array(hs); st = np.array(frames); wds = WD0 - hs * 1e-6
    o = np.argsort(wds); wds_s, st_s, hs_s = wds[o], st[o], hs[o]
    img, kf = fuse(st_s)
    m, t = segment(img); m, _ = segment(img, thr=0.85 * t); ds = disks(m)
    S = render(img.shape, ds, tool.px_um, lambda y, x: 0 * y)
    wd, _, _ = depth(st_s, wds_s, 1.0, 31, "gauss")
    hdff = -(wd - WD0) * 1e6
    r0 = hdff - ndi.uniform_filter(S, 31)
    yy, xx = np.mgrid[:img.shape[0], :img.shape[1]]; sub = (slice(None, None, 4), slice(None, None, 4))
    A = np.c_[np.ones(r0[sub].size), xx[sub].ravel(), yy[sub].ravel()]; b = r0[sub].ravel()
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    for _ in range(4):
        r = b - A @ c; s = 1.4826 * np.median(np.abs(r)); ok = np.abs(r) < 2.5 * s
        c, *_ = np.linalg.lstsq(A[ok], b[ok], rcond=None)
    plane = c[0] + c[1] * xx + c[2] * yy
    H = dict(sphere=S + plane, dff=hdff, plane=plane)
    near = lambda h: wds[np.abs(h[..., None] - hs[None, None, :]).argmin(-1)]
    F = dict(nearest=near(H["sphere"]), sharp=wds_s[kf], dffnear=near(hdff))
    return H, F, len(hs)


def run(task, seed):
    s = open_session(task, seed, prefer="harness"); tw = s.twin; T = S2_TASKS[task]
    tool = S2Tool(tw, T, dof_um(tw, 0, T["target_nm"]), log=lambda *a: None)
    H, F, n = stack_and_maps(tool, tw.Get("AP_WD", 0)[1])
    out = dict(task=task, seed=seed, frames=n, cells={})
    for hk, h in H.items():
        for fk, f in F.items():
            sc = score_s2(s, h, f * 1e3)
            out["cells"]["%s|%s" % (hk, fk)] = dict(score=sc["score"], rms_nm=sc["height_rms_nm"], in_focus=sc["in_focus_fraction"], t=sc["time_s"])
    return out


if __name__ == "__main__":
    tasks = sys.argv[1].split(","); seeds = [int(x) for x in sys.argv[2].split(",")]
    res = []
    for t in tasks:
        for sd in seeds:
            t0 = time.time(); r = run(t, sd); res.append(r)
            c = r["cells"]
            print(t, sd, "frames %d" % r["frames"], "  ".join("%s %.3f (rms %.0f, inf %.3f)" % (k, v["score"], v["rms_nm"], v["in_focus"]) for k, v in c.items() if k.endswith("nearest") or k == "sphere|sharp"), "(wall %.0f s)" % (time.time() - t0), flush=True)
            json.dump(res, open("ablate.json", "w"), indent=0)
    keys = list(res[0]["cells"])
    print("\nmean over %d runs" % len(res))
    for k in keys:
        print("%-18s score %.3f  rms %6.0f nm  in-focus %.3f" % (k, np.mean([r["cells"][k]["score"] for r in res]), np.mean([r["cells"][k]["rms_nm"] for r in res]), np.mean([r["cells"][k]["in_focus"] for r in res])))
