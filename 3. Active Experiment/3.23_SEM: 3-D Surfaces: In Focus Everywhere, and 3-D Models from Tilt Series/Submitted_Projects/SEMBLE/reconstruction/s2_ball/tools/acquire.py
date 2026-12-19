"""Acquire an S2 focus stack on the live twin: scout the height range, choose the step from the DOF, grab the
full-size InLens stack, save frames + truth (practice seeds) + probe curve. Usage: acquire.py TASK SEED F OUTDIR"""
import os, sys, json, time, math
from pathlib import Path
import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter, uniform_filter, laplace, median_filter
from .config import MLM3_ROOT, S2_DATA
sys.path.insert(0, str(MLM3_ROOT))
from mlm3.sem import open_session, grab, last_truth
from mlm3.sem.score import S2_TASKS, score_s2

def main():
    task, seed, FAC, out = sys.argv[1], int(sys.argv[2]), float(sys.argv[3]), Path(sys.argv[4])
    out.mkdir(parents=True, exist_ok=True)
    T = S2_TASKS[task]
    WINDOW = {"tin_balls": (-2.0, 12.0), "paper": (-12.0, 72.0)}[T["specimen"]]
    if os.environ.get("S2_WINDOW"): WINDOW = tuple(float(v) for v in os.environ["S2_WINDOW"].split(","))        # wider scout window (the surface offset differs per seed)
    STORES = ["1024 * 768", "512 * 384", "2048 * 1536"]
    wall0 = time.time()
    s = open_session(task, seed, prefer="edmore"); twin = s.twin
    DET = os.environ.get("S2_DETECTOR", "InLens"); twin.Set("DP_DETECTOR_TYPE", DET); twin.Set("DP_APERTURE", 0)       # InLens (default), SE2, ...
    twin.Set("AP_MAG", T["mag"]); twin.Execute("CMD_SCANRATE5")
    b0, c0 = twin.Get("AP_BRIGHTNESS", 0)[1], twin.Get("AP_CONTRAST", 0)[1]          # restored at the end
    import atexit; atexit.register(lambda: [twin.Set("AP_BRIGHTNESS", float(b0)), twin.Set("AP_CONTRAST", float(c0))])   # restore even on a crash
    if os.environ.get("S2_BRIGHT"): twin.Set("AP_BRIGHTNESS", float(os.environ["S2_BRIGHT"]))
    if os.environ.get("S2_CONTRAST"): twin.Set("AP_CONTRAST", float(os.environ["S2_CONTRAST"]))
    sx0, sy0 = twin.Get("AP_STIG_X", 0)[1], twin.Get("AP_STIG_Y", 0)[1]                 # stigmators, restored at the end
    atexit.register(lambda: [twin.Set("AP_STIG_X", float(sx0)), twin.Set("AP_STIG_Y", float(sy0))])
    if os.environ.get("S2_STIG_X"): twin.Set("AP_STIG_X", float(os.environ["S2_STIG_X"]))
    if os.environ.get("S2_STIG_Y"): twin.Set("AP_STIG_Y", float(os.environ["S2_STIG_Y"]))
    WD0 = twin.Get("AP_WD", 0)[1]

    # --- depth of field (20 um aperture, task target), cached per task
    cache = S2_DATA.parent / "dof_cache.json"; C = json.load(open(cache)) if cache.exists() else {}
    if task not in C:
        def dof_um(ap, target_nm, zmax=1e-3):
            total = 0.0
            for sgn in (1, -1):
                lo, hi = 0.0, zmax
                d = lambda z: twin.TwinColumn({"aperture": ap, "defocus_nm": sgn * z * 1e9})["d50_nm"]
                if d(hi) <= target_nm: total += hi; continue
                for _ in range(18):
                    mid = 0.5 * (lo + hi); lo, hi = (mid, hi) if d(mid) <= target_nm else (lo, mid)
                total += lo
            return total * 1e6
        C[task] = dof_um(0, T["target_nm"]); json.dump(C, open(cache, "w"))
    DOF = C[task]; print("DOF %.2f um" % DOF, flush=True)

    # --- scout: coarse low-res stack over the window; per-pixel confident peaks give the lowest and highest surface
    def dog_energy(F, sg=1.0, win=15):
        return np.array([uniform_filter((gaussian_filter(f, sg) - gaussian_filter(f, 2 * sg)) ** 2, win) for f in F])
    reuse = os.environ.get("S2_REUSE")
    fixed = os.environ.get("S2_RANGE")                      # "lo,hi" um: skip the scout, use the relief given in the task text (no truth used)
    if reuse: sh = np.array([0.0])
    twin.Set("DP_IMAGE_STORE", STORES[1])
    sstep = max(DOF, (WINDOW[1] - WINDOW[0]) / 12.0)
    sh = np.arange(WINDOW[1], WINDOW[0] - 1e-9, -sstep)
    if reuse or fixed: sh = sh[:0]
    SF = []
    for h in sh:
        twin.Set("AP_WD", float(WD0 - h * 1e-6)); SF.append(grab(twin).astype(np.float32))
    if reuse:
        heights = np.load(reuse)["heights"]; lo_h, hi_h = float(heights.min()), float(heights.max()); N = len(heights)
        if os.environ.get("S2_STEP_UM"):                     # same height range, finer step (overlapping depth of field)
            N = int(math.ceil((hi_h - lo_h) / float(os.environ["S2_STEP_UM"]))) + 1; heights = np.linspace(hi_h, lo_h, N)
    elif fixed:
        lo_h, hi_h = (float(v) for v in fixed.split(","))
        step = float(os.environ.get("S2_STEP_UM", DOF * FAC)); N = max(2, int(math.ceil((hi_h - lo_h) / step)) + 1)
        heights = np.linspace(hi_h, lo_h, N)
    else:
        E = dog_energy(np.array(SF)); fl = np.percentile(E, 10, axis=0)
        k = E.argmax(0); conf = (E.max(0) - fl) / (fl + 1e-6)
        good = conf > np.percentile(conf, 50)
        hp = sh[k][good]
        lo_h, hi_h = np.percentile(hp, 1) - 0.5 * DOF, np.percentile(hp, 99) + 0.5 * DOF
        hi_h += float(os.environ.get("S2_TOP_MARGIN", 0.0))       # textureless ball tops are dropped by the confidence filter, so the scout's top is too low
        lo_h, hi_h = max(lo_h, WINDOW[0]), min(hi_h, WINDOW[1])
        step = DOF * FAC; N = max(2, int(math.ceil((hi_h - lo_h) / step)) + 1)
        heights = np.linspace(hi_h, lo_h, N)
    print("scout: %d frames step %.1f -> range %.1f..%.1f um; stack: N=%d step %.2f um (f=%.2f); clock %.1f s"
          % (len(sh), sstep, lo_h, hi_h, N, heights[0] - heights[1], FAC, s.clock_s), flush=True)

    # --- full-size stack
    twin.Set("DP_IMAGE_STORE", STORES[T["store"]]); twin.Set("AP_MAG", T["mag"]); twin.Execute("CMD_SCANRATE5")
    frames = []
    px_ref = float(twin.Get("AP_PIXEL_SIZE", 0)[1] * 1e9); px_log = []; regrabs = 0         # pixel size right after the first set of the task magnification
    def grab_at(h):
        # the twin can change the field of view after a WD change (S2-d: zoom 2.31x on the high frames): put the magnification back and check
        global_regrabs = 0
        for attempt in range(3):
            twin.Set("AP_WD", float(WD0 - h * 1e-6))
            if os.environ.get("S2_MAGFIX"): twin.Set("AP_MAG", T["mag"])           # opt-in until tested on the twin
            px = float(twin.Get("AP_PIXEL_SIZE", 0)[1] * 1e9)
            if not os.environ.get("S2_MAGFIX") or abs(px / px_ref - 1.0) < 1e-3: break
            global_regrabs += 1
        px_log.append(px); return grab(twin), global_regrabs
    for i, h in enumerate(heights):
        f, r = grab_at(h); frames.append(f); regrabs += r; print("frame", i, "px %.2f" % px_log[-1], flush=True)
    frames = np.array(frames, np.uint8)
    t_stack = s.clock_s
    absd = None
    if os.environ.get("S2_ABSD"):                          # supplementary aBSD sets: segments A,B,C,D at each height (um) of "h1,h2,...", taken before the scored grab
        twin.Set("DP_DETECTOR_TYPE", "aBSD"); ah = ([float(lo_h) + 0.5, 0.5 * (float(lo_h) + float(hi_h))] if os.environ["S2_ABSD"] == "auto" else [float(v) for v in os.environ["S2_ABSD"].split(",")]); af = []
        for h in ah:
            row = []
            for sg in "ABCD":
                twin.Set("DP_ABSD_SEGMENT", sg); f, _ = grab_at(h); row.append(f)
            af.append(row)
        absd = dict(frames=np.array(af, np.uint8), heights=np.array(ah)); twin.Set("DP_DETECTOR_TYPE", DET); t_absd = s.clock_s - t_stack
        print("aBSD: %d heights x 4 segments, clock %.1f s" % (len(ah), t_absd), flush=True)
    grab_at(float(np.mean(heights)))       # the scored field is grabbed last, also at the task magnification
    L = last_truth(twin)
    wd_true = np.asarray(L["wd_true_m"], np.float32); off = float(L.get("wd_offset_m", 0.0))
    grid = np.linspace(-150e-6, 150e-6, 151)
    d50 = np.array(twin.TwinProbe(list(grid))["d50_m"]) * 1e9
    px_nm = float(twin.Get("AP_PIXEL_SIZE", 0)[1] * 1e9)

    # --- baseline (notebook estimator) scored with the official function
    sharp = np.array([uniform_filter(laplace(uniform_filter(f.astype(float), 2)) ** 2, 25) / (uniform_filter(f.astype(float), 25) + 1) for f in frames])
    kk = median_filter(np.argmax(sharp, 0), 15); wds = WD0 - heights * 1e-6
    wd_px = wds[kk]; hb = (WD0 - wd_px) * 1e6
    base = score_s2(s, hb, wd_px * 1e3); print("BASELINE", base, flush=True)

    if absd is not None: np.savez_compressed(out / "absd.npz", **absd)
    np.savez_compressed(out / "stack.npz", frames=frames, heights=heights, wd0=WD0, wd_true=wd_true, off=off, grid=grid, d50=d50)
    meta = dict(task=task, seed=seed, kv=T["eht_kv"], mag=T["mag"], pixel_nm=px_nm, detector=DET, aperture_um=20.0, absd_heights_um=(None if absd is None else absd["heights"].tolist()), clipped_pct=[float(((f == 0) | (f == 255)).mean() * 100) for f in frames],
                target_nm=T["target_nm"], dof_um=DOF, factor=FAC, step_um=float(heights[0] - heights[1]), n_frames=int(N),
                height_range_um=[float(lo_h), float(hi_h)], wd0_m=WD0, instrument_time_s=float(t_stack),
                clock_after_final_s=float(s.clock_s), image_size=[int(frames.shape[2]), int(frames.shape[1])],
                baseline=base, wall_s=time.time() - wall0, frame_pixel_nm=px_log, pixel_ref_nm=px_ref, magnification_resets=regrabs,
                brightness=float(twin.Get('AP_BRIGHTNESS', 0)[1]), contrast=float(twin.Get('AP_CONTRAST', 0)[1]), stig_x=float(twin.Get('AP_STIG_X', 0)[1]), stig_y=float(twin.Get('AP_STIG_Y', 0)[1]))
    json.dump(meta, open(out / "acq.json", "w"), indent=1, default=float)
    twin.Set("AP_BRIGHTNESS", float(b0)); twin.Set("AP_CONTRAST", float(c0))       # leave the shared twin as found
    print("done wall %.0f s, instrument %.0f s" % (time.time() - wall0, t_stack), flush=True)

if __name__ == "__main__":
    main()
