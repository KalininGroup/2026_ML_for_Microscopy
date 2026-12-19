"""LIVE end-to-end S2-b run on the twin with Console's frozen_i method (nothing from truth inside the method; truth only in the official score_s2 at the very end).
Usage: s2b_live.py SEED OUTDIR [FAC]      (run from MLM3_Challenges/sem_3d_surface with EDMORE set; one twin job at a time)
Steps: (1) coarse scout at stigmator 0 -> substrate focus height + height range; (2) 5 images at stig (0,0),(+-6,0),(0,+-6) at the substrate focus ->
estimated stigmator (paraboloid fit of log gradient energy, clamped +-6) which is APPLIED; (3) InLens stack at 2048x1536 at that stigmator; (4) aBSD A-D at the
mid height; (5) ball model of Task G/I (frozen_i settings), height map shifted to the stig (0,0) frame; (6) set WD to the mean of the map, grab the scored field last,
official score_s2. The clock of the session counts everything, scout and stigmator images included.
Uses reconstruction/s2_ball (frozen_j.json). Machine-specific: runs inside the local s2tools package next to the MLM3 challenge repo."""
import os, sys, json, time, math, atexit
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter, shift as nshift
from .config import MLM3_ROOT, S2_DATA
sys.path.insert(0, str(MLM3_ROOT))
from mlm3.sem import open_session, grab, last_truth
from mlm3.sem.score import S2_TASKS, score_s2
from reconstruction.s2_ball import pipeline as PL      # the repo package (frozen_j.json inside)


stig_estimate = PL.stig_estimate


def ball_model(st, absd, I0, c):
    return PL.height_map(st["F"], st["H"], absd[c["absd_height_index"]], st["meta"]["pixel_nm"], I0, dict(ball=c))


def main():
    seed, out = int(sys.argv[1]), Path(sys.argv[2]); FAC = float(sys.argv[3]) if len(sys.argv) > 3 else 0.5; out.mkdir(parents=True, exist_ok=True)
    task = "S2-b"; T = S2_TASKS[task]; CFG = PL.CFG; wall0 = time.time(); log = {}
    WINDOW = (-12.0, 14.0); STORES = ["1024 * 768", "512 * 384", "2048 * 1536"]
    s = open_session(task, seed, prefer="edmore"); twin = s.twin
    twin.Set("DP_DETECTOR_TYPE", "InLens"); twin.Set("DP_APERTURE", 0); twin.Set("AP_MAG", T["mag"]); twin.Execute("CMD_SCANRATE5")
    b0, c0 = twin.Get("AP_BRIGHTNESS", 0)[1], twin.Get("AP_CONTRAST", 0)[1]; sx0, sy0 = twin.Get("AP_STIG_X", 0)[1], twin.Get("AP_STIG_Y", 0)[1]
    atexit.register(lambda: [twin.Set("AP_BRIGHTNESS", float(b0)), twin.Set("AP_CONTRAST", float(c0)), twin.Set("AP_STIG_X", float(sx0)), twin.Set("AP_STIG_Y", float(sy0))])
    WD0 = twin.Get("AP_WD", 0)[1]; twin.Set("AP_STIG_X", 0.0); twin.Set("AP_STIG_Y", 0.0)
    cache = S2_DATA.parent / "dof_cache.json"; DOF = json.load(open(cache))[task]; print("DOF %.2f um, clock %.1f s" % (DOF, s.clock_s), flush=True)
    dog = lambda F, sg=1.0, win=15: np.array([uniform_filter((gaussian_filter(f, sg) - gaussian_filter(f, 2 * sg)) ** 2, win) for f in F])

    # (1) scout at stigmator 0
    twin.Set("DP_IMAGE_STORE", STORES[1]); sstep = max(DOF, (WINDOW[1] - WINDOW[0]) / 12.0); sh = np.arange(WINDOW[1], WINDOW[0] - 1e-9, -sstep); SF = []
    for h in sh:
        twin.Set("AP_WD", float(WD0 - h * 1e-6)); SF.append(grab(twin).astype(np.float32))
    E = dog(np.array(SF)); fl = np.percentile(E, 10, axis=0); k = E.argmax(0); conf = (E.max(0) - fl) / (fl + 1e-6); good = conf > np.percentile(conf, 50); hp = sh[k][good]
    lo_h, hi_h = np.percentile(hp, 1) - 0.5 * DOF, np.percentile(hp, 99) + 0.5 * DOF; lo_h, hi_h = max(lo_h, WINDOW[0]), min(hi_h, WINDOW[1])
    em = E.reshape(len(E), -1).mean(1); kk = int(em.argmax()); h_sub = float(sh[kk])
    if 0 < kk < len(em) - 1:
        a, b, c = em[kk - 1], em[kk], em[kk + 1]; d = a - 2 * b + c
        if abs(d) > 1e-12: h_sub = float(sh[kk] + 0.5 * (a - c) / d * (sh[kk + 1] - sh[kk]))
    h_sub = float(np.clip(h_sub, sh.min(), sh.max())); log["clock_scout"] = s.clock_s
    print("scout: range %.1f..%.1f um, substrate focus at %.1f um, clock %.1f s" % (lo_h, hi_h, h_sub, s.clock_s), flush=True)

    # (2) stigmator from 5 images at the substrate focus, then apply it
    twin.Set("AP_WD", float(WD0 - h_sub * 1e-6)); twin.Set("DP_IMAGE_STORE", STORES[0]); st_step = CFG["stig"]["step"]; stigs, imgs = [], []
    for sx, sy in ((0.0, 0.0), (st_step, 0.0), (-st_step, 0.0), (0.0, st_step), (0.0, -st_step)):
        twin.Set("AP_STIG_X", sx); twin.Set("AP_STIG_Y", sy); imgs.append(grab(twin).astype(np.uint8)); stigs.append((sx, sy))
    q, nimg = stig_estimate(np.array(stigs), np.array(imgs), CFG["stig"]); I0 = imgs[0]
    twin.Set("AP_STIG_X", float(q[0])); twin.Set("AP_STIG_Y", float(q[1])); log["clock_stig"] = s.clock_s
    print("stigmator estimate (%+.2f, %+.2f) from %d images, applied; clock %.1f s" % (q[0], q[1], nimg, s.clock_s), flush=True)

    # (3) full-size InLens stack at the estimated stigmator
    step = DOF * FAC; N = max(2, int(math.ceil((hi_h - lo_h) / step)) + 1); heights = np.linspace(hi_h, lo_h, N)
    twin.Set("DP_IMAGE_STORE", STORES[T["store"]]); twin.Set("AP_MAG", T["mag"]); twin.Execute("CMD_SCANRATE5")
    px_ref = float(twin.Get("AP_PIXEL_SIZE", 0)[1] * 1e9); px_log = []

    def grab_at(h):
        for attempt in range(3):
            twin.Set("AP_WD", float(WD0 - h * 1e-6)); twin.Set("AP_MAG", T["mag"]); px = float(twin.Get("AP_PIXEL_SIZE", 0)[1] * 1e9)
            if abs(px / px_ref - 1.0) < 1e-3: break
        px_log.append(px); return grab(twin)
    frames = np.array([grab_at(h) for h in heights], np.uint8); log["clock_stack"] = s.clock_s
    print("stack: %d frames, step %.2f um, clock %.1f s" % (N, heights[0] - heights[1], s.clock_s), flush=True)

    # (4) aBSD A-D at the mid height
    h_ab = 0.5 * (lo_h + hi_h); twin.Set("DP_DETECTOR_TYPE", "aBSD"); row = []
    for sg in "ABCD":
        twin.Set("DP_ABSD_SEGMENT", sg); row.append(grab_at(h_ab))
    A1 = np.array(row, np.uint8); twin.Set("DP_DETECTOR_TYPE", "InLens"); log["clock_absd"] = s.clock_s
    print("aBSD at %.1f um, clock %.1f s" % (h_ab, s.clock_s), flush=True)

    # (5) reconstruction: frozen_i ball model, no truth
    px_nm = float(twin.Get("AP_PIXEL_SIZE", 0)[1] * 1e9); st = dict(F=frames, H=heights, wd0=float(WD0), N0=len(heights), meta=dict(pixel_nm=px_nm))
    C = dict(CFG["ball"]); C["absd_height_index"] = 0; hb, info = ball_model(st, A1[None], I0, C)
    wd_px = WD0 - hb * 1e-6; hmap = (WD0 - wd_px) * 1e6; print("ball model: %d balls, %d border fits, shift %s px" % (info["balls"], info["ncut"], [round(x, 1) for x in info["shift"]]), flush=True)

    # (6) scored field last (stigmator stays at the estimate), official score
    grab_at(float(np.mean(hmap))); res = score_s2(s, hmap, wd_px * 1e3); log["clock_final"] = s.clock_s
    print("SCORE", res, flush=True)
    np.savez_compressed(out / "live.npz", frames=frames, heights=heights, absd=A1, stig_images=np.array(imgs), stig_settings=np.array(stigs), height_um=hmap.astype(np.float32), wd0=WD0)
    meta = dict(task=task, seed=seed, method="frozen_i live", stig_est=[float(q[0]), float(q[1])], n_stig_images=nimg, h_sub_um=h_sub, height_range_um=[float(lo_h), float(hi_h)], n_frames=int(N), step_um=float(heights[0] - heights[1]),
                absd_height_um=h_ab, balls=info["balls"], ncut=info["ncut"], shift_px=list(map(float, info["shift"])), pixel_nm=px_nm, frame_pixel_nm=px_log, score=res, clocks=log, wall_s=time.time() - wall0)
    json.dump(meta, open(out / "live.json", "w"), indent=1, default=float); print("done wall %.0f s" % (time.time() - wall0), flush=True)


if __name__ == "__main__":
    main()
