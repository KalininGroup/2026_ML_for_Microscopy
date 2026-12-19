"""Training data for the paper height model (practice seeds only, distinct from the evaluation seeds 1-5):
per seed, frames at stage tilts (default +8 and -4 deg, the stage's lower limit) and at tilt 0 (last, so the truth is
that of the tilt-0 field), each at the given heights above the start WD; plus the true height of every tilt-0 pixel.
usage: collect_train.py TASK SEED0 SEED1 [tilts] [heights] [rate] [store of the tilted frames, e.g. 1024]"""
import sys, time, numpy as np
from envsem import *
from pathlib import Path
from mlm3.sem import open_session, grab, last_truth
from mlm3.sem.score import S2_TASKS
from mlm3.sem.api import image_angle_deg
OUT = Path(__file__).resolve().parent / "scratch" / "train"; OUT.mkdir(parents=True, exist_ok=True)
task, s0, s1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
tilts = [float(v) for v in (sys.argv[4] if len(sys.argv) > 4 else "8,-4").split(",")]
hts = [float(v) for v in (sys.argv[5] if len(sys.argv) > 5 else "30").split(",")]
rate = int(sys.argv[6]) if len(sys.argv) > 6 else 3
tstore = {"1024": "1024 * 768", "2048": "2048 * 1536"}[sys.argv[7] if len(sys.argv) > 7 else "2048"]
for seed in range(s0, s1 + 1):
    f = OUT / f"{task}_{seed}.npz"
    if f.exists():
        continue
    t0 = time.time()
    s = open_session(task, seed, prefer="harness"); tw = s.twin; T = S2_TASKS[task]
    tw.Set("DP_IMAGE_STORE", "2048 * 1536"); tw.Set("AP_MAG", T["mag"]); tw.Execute("CMD_SCANRATE%d" % rate)
    WD0 = tw.Get("AP_WD", 0)[1]
    x, y, z = s.sem.stage["x_mm"], s.sem.stage["y_mm"], s.sem.stage["z_mm"]
    out = dict(WD0=WD0, hts=np.array(hts), tilts=np.array(tilts), angle=image_angle_deg(tw))
    for tl in tilts + [0.0]:
        tw.MoveStage(x * 1e-3, y * 1e-3, z * 1e-3, tl, 0)
        tw.Set("DP_IMAGE_STORE", tstore if tl else "2048 * 1536")
        fr = []
        for h in hts:
            tw.Set("AP_WD", WD0 - h * 1e-6); fr.append(grab(tw).astype(np.uint8))
        out["tilt_%g" % tl] = np.array(fr)
    L = last_truth(tw, ("wd_true_m",))
    out["wd_true"] = np.asarray(L["wd_true_m"], np.float32); out["wd_offset"] = float(L.get("wd_offset_m", 0.0))
    np.savez_compressed(f, **out)
    print(task, seed, "wall %.0f s" % (time.time() - t0), flush=True)
