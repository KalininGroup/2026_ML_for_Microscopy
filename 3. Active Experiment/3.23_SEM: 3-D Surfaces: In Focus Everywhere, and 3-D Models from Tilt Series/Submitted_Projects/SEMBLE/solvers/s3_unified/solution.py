"""Challenge 3.23, task S3 (all four samples): solve_s3(session, out_path) as the organisers call it.

On the SEM twin the clock is wall time from the session start (grabs at their scan time), so computing counts as
instrument time. Hence: the RoMa model is loaded when this file is imported (before the session opens), and every
tilt pair is matched in a background thread as soon as its two views exist, while the stage moves on.

1. acquisition: 5 kV InLens 512x384, tilts x rotations 0/90/180/270, one focus correction at 0 deg, stage metadata
   per frame (no hidden state is read)
2. RoMa dense matches between neighbouring tilts (GPU if there is one), overlapped with step 1
3. exact stage cameras -> triangulation -> multi-pair vote fusion; shape check; image sphere model or cloud sphere fill
   only where the data say spheres (pipeline.py); PLY in um, region frame

Settings can be changed by environment variables for tests: S3_TILTS, S3_SCANRATE, S3_COARSE, S3_UPSCALE.

    python sem_3d_surface/evaluate.py --solution S3_unified/code/solution.py --task S3-d --seeds 3"""
import sys, os, json, time, tempfile, threading, queue
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))

TILTS = tuple(int(x) for x in os.environ.get("S3_TILTS", "0,10,20,30,40,50,60").split(","))
ROTS = (0, 90, 180, 270)
SCANRATE = int(os.environ.get("S3_SCANRATE", "9"))

# ---- loaded at import, before the evaluator opens the session (not instrument time)
import torch
from PIL import Image
from romatch import roma_outdoor
try:                                              # RoMa's fast correlation is a compiled CUDA extension; without it
    import local_corr                             # (CPU-only installs, the team server) use RoMa's plain-torch version
    _CUSTOM_CORR = True
except ImportError:
    _CUSTOM_CORR = False
import pipeline                                   # numpy / scipy / open3d / cv2 imports done here too
DEV = "cuda" if torch.cuda.is_available() else "cpu"
# full resolution on a GPU; on a CPU a lighter matcher (13 s instead of 32 s per pair, keeps up with the stage)
COARSE = int(os.environ.get("S3_COARSE", "420" if DEV == "cuda" else "280"))
UPSCALE = float(os.environ.get("S3_UPSCALE", "1.0" if DEV == "cuda" else "0.5"))
torch.set_num_threads(os.cpu_count())
_H, _W = int(round(384 * UPSCALE / 8) * 8), int(round(512 * UPSCALE / 8) * 8)
MODEL = roma_outdoor(device=DEV, coarse_res=COARSE, upsample_res=(_H, _W), use_custom_corr=_CUSTOM_CORR)
MODEL.sample_mode = "threshold"


_MATCH_ERRORS = []                                # a failure in the matching thread, re-raised by solve_s3


def _match_worker(out, jobs):
    try:
        _match_loop(out, jobs)
    except BaseException as e:
        _MATCH_ERRORS.append(e)


def _match_loop(out, jobs):
    (out / "roma").mkdir(exist_ok=True)
    while True:
        job = jobs.get()
        if job is None:
            return
        a, b = job
        with torch.inference_mode():
            warp, cert = MODEL.match(str(out / (a + ".png")), str(out / (b + ".png")), device=DEV)
            m, c = MODEL.sample(warp, cert, num=40000)
            pA, pB = MODEL.to_pixel_coordinates(m, 384, 512, 384, 512)
        np.savez_compressed(out / "roma" / ("%s__%s.npz" % (a, b)), pA=pA.cpu().numpy().astype(np.float32),
                            pB=pB.cpu().numpy().astype(np.float32), c=c.cpu().numpy().astype(np.float32))


def acquire(session, out, jobs):
    from mlm3.sem import grab, set_kv, image_angle_deg
    from mlm3.sem.score import S3_TASKS
    from scipy.ndimage import gaussian_filter
    twin, T = session.twin, S3_TASKS[session.task]
    field = 1.3 * T["roi_um"]
    set_kv(twin, 5.0)
    twin.Set("DP_DETECTOR_TYPE", "InLens"); twin.Set("DP_IMAGE_STORE", "512 * 384")
    twin.Set("AP_MAG", 1003.4e-3 / (field * 1e-6))
    px = float(twin.Get("AP_PIXEL_SIZE", 0)[1]) * 1e6
    angle = image_angle_deg(twin)

    def sharp(im):                                   # smoothed gradient energy: robust to the noise of fast scans
        f = gaussian_filter(im.astype(float), 1.5)
        gy, gx = np.gradient(f)
        return float(np.mean(gx * gx + gy * gy) / (f.mean() + 1) ** 2)

    twin.Execute("CMD_SCANRATE5")
    session.goto_region(0)
    wd0 = float(twin.Get("AP_WD", 0)[1])
    centre = 0.0
    for half, n in ((12.0, 13), (2.0, 9), (0.5, 9)):  # coarse-to-fine focus at 0 deg, parabola through the best three
        d = centre + np.linspace(-half, half, n)
        sh = []
        for x in d:
            twin.Set("AP_WD", wd0 + x * 1e-6); sh.append(sharp(grab(twin)))
        k = int(np.clip(np.argmax(sh), 1, len(sh) - 2))
        a, b, c = sh[k - 1], sh[k], sh[k + 1]
        centre = float(d[k] + np.clip(0.5 * (a - c) / (a - 2 * b + c), -1, 1) * (d[1] - d[0]))
    corr = centre * 1e-6
    twin.Execute("CMD_SCANRATE%d" % SCANRATE)
    meta = dict(task=session.task, seed=session.seed, scanrate=SCANRATE, kv=5.0, detector="InLens", store="512 * 384",
                field_um=field, pixel_um=px, image_angle_deg=angle, roi_um=list(session.roi_um),
                pivot_mm=list(session.pivot_mm()), focus_corr_m=corr, tau_nm=T["tau_nm"], roi_size_um=T["roi_um"], frames=[])
    for i, tilt in enumerate(TILTS):
        for rot in ROTS:
            rise = session.goto_region(tilt, rot, wd_correction_m=corr)
            img = grab(twin)
            _, x, y, z, t_, r_, m_ = twin.GetStagePosition()
            name = "t%02d_r%03d" % (tilt, rot)
            np.save(out / (name + ".npy"), img)
            Image.fromarray(np.stack([img] * 3, -1)).save(out / (name + ".png"))
            meta["frames"].append(dict(name=name, tilt_deg=tilt, rot_deg=rot, stage_x_mm=x * 1e3, stage_y_mm=y * 1e3,
                                       stage_z_mm=z * 1e3, stage_t_deg=t_, stage_r_deg=r_,
                                       wd_mm=float(twin.Get("AP_WD", 0)[1]) * 1e3, rise_um=rise,
                                       pixel_um=float(twin.Get("AP_PIXEL_SIZE", 0)[1]) * 1e6,
                                       image_angle_deg=image_angle_deg(twin), clock_s=session.clock_s))
            if i:                                    # this view and the one a tilt step lower: match now
                jobs.put(("t%02d_r%03d" % (TILTS[i - 1], rot), name))
    meta["total_clock_s"] = session.clock_s
    json.dump(meta, open(out / "meta.json", "w"), indent=1)
    return meta


def _save_ply(path, pts):
    """ASCII point-cloud PLY, the same layout the twin's own writer gives (team copy: solvers may not import it)."""
    with open(path, "w") as f:
        f.write("ply\nformat ascii 1.0\nelement vertex %d\nproperty float x\nproperty float y\nproperty float z\n"
                "end_header\n" % len(pts))
        np.savetxt(f, pts, fmt="%.4f")


def solve_s3(session, out_path):
    work = Path(tempfile.mkdtemp(prefix="s3_"))
    t0 = time.time()
    jobs = queue.Queue()
    _MATCH_ERRORS.clear()
    worker = threading.Thread(target=_match_worker, args=(work, jobs), daemon=True)
    worker.start()
    meta = acquire(session, work, jobs)
    print("acquired %d views, clock %.0f s, wall %.0f s" % (len(meta["frames"]), session.clock_s, time.time() - t0), flush=True)
    jobs.put(None)
    worker.join()
    if _MATCH_ERRORS:
        raise RuntimeError("RoMa matching failed: %r" % _MATCH_ERRORS[0]) from _MATCH_ERRORS[0]
    print("matched, clock %.0f s, wall %.0f s" % (session.clock_s, time.time() - t0), flush=True)
    M, log, _, _, _ = pipeline.reconstruct(work, maxdt=max(np.diff(TILTS)))
    _save_ply(str(out_path), M)
    print("model: %s, %d points, clock %.0f s, wall %.0f s" % (log["mode"], len(M), session.clock_s, time.time() - t0), flush=True)
