"""Cache frames of a paper task (practice seeds) for offline method development: a focus series at tilt 0 and
frames at small stage tilts (stereo), with the per-pixel truth of the tilt-0 field.
usage: stereo_collect.py TASK SEED [tilts, e.g. -8,8] [heights um, e.g. 0,20,40] [scan rate]"""
import sys, time, numpy as np
from envsem import *
from pathlib import Path
from mlm3.sem import open_session, grab, last_truth
from mlm3.sem.score import S2_TASKS
from mlm3.sem.api import image_angle_deg
SCRATCH = Path(__file__).resolve().parent / "scratch"; SCRATCH.mkdir(exist_ok=True)
task, seed = sys.argv[1], int(sys.argv[2])
tilts = [float(v) for v in (sys.argv[3] if len(sys.argv) > 3 else "-8,8").split(",")]
hts = [float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "0,15,30,45,60").split(",")]
rate = int(sys.argv[5]) if len(sys.argv) > 5 else 3
s = open_session(task, seed, prefer="harness"); tw = s.twin; T = S2_TASKS[task]
tw.Set("DP_IMAGE_STORE", "2048 * 1536"); tw.Set("AP_MAG", T["mag"]); tw.Execute("CMD_SCANRATE%d" % rate)
WD0 = tw.Get("AP_WD", 0)[1]; st0 = tw.GetStagePosition()
x, y, z = s.sem.stage["x_mm"], s.sem.stage["y_mm"], s.sem.stage["z_mm"]
out = dict(WD0=WD0, hts=np.array(hts), tilts=np.array(tilts), angle=image_angle_deg(tw))
t0 = time.time()
for tl in tilts:
    s.twin.MoveStage(x * 1e-3, y * 1e-3, z * 1e-3, tl, 0)
    fr = []
    for h in hts:
        tw.Set("AP_WD", WD0 - h * 1e-6); fr.append(grab(tw).astype(np.uint8))
    out["tilt_%g" % tl] = np.array(fr)
    L = last_truth(tw, ("wd_true_m", "world_nm"))
    if "world_nm" in L:
        out["world_%g" % tl] = np.asarray(L["world_nm"], np.float32)
    print("tilt", tl, "frames", len(fr), "wall %.0f s" % (time.time() - t0), flush=True)
s.twin.MoveStage(x * 1e-3, y * 1e-3, z * 1e-3, 0, 0)
fr = []
for h in hts:
    tw.Set("AP_WD", WD0 - h * 1e-6); fr.append(grab(tw).astype(np.uint8))
out["tilt_0"] = np.array(fr)
L = last_truth(tw, ("wd_true_m", "height_nm"))
out["wd_true"] = np.asarray(L["wd_true_m"]); out["wd_offset"] = float(L.get("wd_offset_m", 0.0))
out["height_nm"] = np.asarray(L["height_nm"]); out["clock"] = s.clock_s
np.savez_compressed(SCRATCH / f"stereo_{task}_{seed}.npz", **out)
h = -(out["wd_true"] - out["wd_offset"] - WD0) * 1e6
print(task, seed, "instrument %.1f s" % s.clock_s, "wall %.0f s" % (time.time() - t0), "h_true %.1f..%.1f um, std %.1f" % (h.min(), h.max(), h.std()), flush=True)
