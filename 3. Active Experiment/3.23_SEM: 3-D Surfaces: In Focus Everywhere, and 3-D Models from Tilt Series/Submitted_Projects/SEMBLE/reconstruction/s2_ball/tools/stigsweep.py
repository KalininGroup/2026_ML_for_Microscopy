"""S2-b stigmator sweep on the live twin (development data for an image-based stigmator estimate). Usage: stigsweep.py TASK SEED OUTDIR
At one fixed working distance (the focus level of the substrate, found from a coarse scout at stigmator 0), grab an image at every stigmator
(x,y) of a grid and record the twin's probe d50 curve (truth, for judging only). Saves OUTDIR/stigsweep.npz and best_stig.json (the grid point with the
smallest d50 floor = an oracle setting, used only to capture the stack for ball-model development). The stigmators are restored at the end."""
import os, sys, json, time
from pathlib import Path
import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter
from .config import MLM3_ROOT
sys.path.insert(0, str(MLM3_ROOT))
from mlm3.sem import open_session, grab
from mlm3.sem.score import S2_TASKS

def main():
    task, seed, out = sys.argv[1], int(sys.argv[2]), Path(sys.argv[3]); out.mkdir(parents=True, exist_ok=True)
    T = S2_TASKS[task]; vals = [float(v) for v in os.environ.get("S2_STIG_GRID", "-6,-3,0,3,6").split(",")]
    s = open_session(task, seed, prefer="edmore"); twin = s.twin
    twin.Set("DP_DETECTOR_TYPE", "InLens"); twin.Set("DP_APERTURE", 0); twin.Set("AP_MAG", T["mag"]); twin.Execute("CMD_SCANRATE5")
    sx0, sy0 = twin.Get("AP_STIG_X", 0)[1], twin.Get("AP_STIG_Y", 0)[1]
    import atexit; atexit.register(lambda: [twin.Set("AP_STIG_X", float(sx0)), twin.Set("AP_STIG_Y", float(sy0))])
    WD0 = twin.Get("AP_WD", 0)[1]; t0 = time.time()
    twin.Set("AP_STIG_X", 0.0); twin.Set("AP_STIG_Y", 0.0); twin.Set("DP_IMAGE_STORE", "512 * 384")
    sh = np.arange(14.0, -12.0 - 1e-9, -2.0); E = []
    for h in sh:
        twin.Set("AP_WD", float(WD0 - h * 1e-6)); f = grab(twin).astype(np.float32)
        E.append(float(np.mean((gaussian_filter(f, 1.0) - gaussian_filter(f, 2.0)) ** 2)))
    E = np.array(E); k = int(E.argmax())
    if 0 < k < len(E) - 1:                                   # parabola through the 3 points around the peak
        a, b, c = E[k - 1], E[k], E[k + 1]; d = (a - 2 * b + c); off = 0.5 * (a - c) / d if abs(d) > 1e-12 else 0.0
        h_sub = float(sh[k] + off * (sh[k + 1] - sh[k]))
    else: h_sub = float(sh[k])
    h_sub = float(np.clip(h_sub, sh.min(), sh.max())); print("scout energy peak at height %.1f um (index %d of %d); energies %s" % (h_sub, k, len(sh), np.round(E / E.max(), 2).tolist()), flush=True)
    twin.Set("AP_WD", float(WD0 - h_sub * 1e-6)); twin.Set("DP_IMAGE_STORE", "1024 * 768")
    grid = np.linspace(-150e-6, 150e-6, 151); stigs, imgs, d50s = [], [], []
    for sx in vals:
        for sy in vals:
            twin.Set("AP_STIG_X", float(sx)); twin.Set("AP_STIG_Y", float(sy))
            imgs.append(grab(twin).astype(np.uint8)); d50s.append(np.array(twin.TwinProbe(list(grid))["d50_m"]) * 1e9); stigs.append((sx, sy))
            print("stig %5.1f %5.1f  d50 floor %.1f nm  (%d/%d, wall %.0f s)" % (sx, sy, d50s[-1].min(), len(stigs), len(vals) ** 2, time.time() - t0), flush=True)
    floors = np.array([d.min() for d in d50s]); b = int(floors.argmin()); best = dict(stig_x=float(stigs[b][0]), stig_y=float(stigs[b][1]), d50_floor_nm=float(floors[b]), d50_floor_stig0_nm=float(floors[stigs.index((0.0, 0.0))]) if (0.0, 0.0) in stigs else None)
    np.savez_compressed(out / "stigsweep.npz", stigs=np.array(stigs), images=np.array(imgs), d50=np.array(d50s), grid=grid, wd_m=float(WD0 - h_sub * 1e-6), wd0_m=float(WD0), h_sub_um=h_sub, scout_heights=sh, scout_energy=E)
    json.dump(best, open(out / "best_stig.json", "w")); print("BEST", best, "wall %.0f s" % (time.time() - t0), flush=True)

if __name__ == "__main__":
    main()
