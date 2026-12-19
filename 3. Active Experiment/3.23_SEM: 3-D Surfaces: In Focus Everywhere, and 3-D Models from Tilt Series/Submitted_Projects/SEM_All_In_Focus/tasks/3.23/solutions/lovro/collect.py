"""Acquire a dense focal stack on the harness and cache it (practice seeds) with the per-pixel truth."""
import sys, time, numpy as np
from envsem import *
from pathlib import Path
SCRATCH = Path(__file__).resolve().parent / "scratch"; SCRATCH.mkdir(exist_ok=True)
from mlm3.sem import open_session, grab, last_truth
from mlm3.sem.score import S2_TASKS
task, seed, rate, step = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
s = open_session(task, seed, prefer="harness"); tw = s.twin; T = S2_TASKS[task]
H = {"tin_balls": (-4.0, 16.0), "paper": (-60.0, 140.0)}[T["specimen"]]
tw.Set("DP_IMAGE_STORE", "2048 * 1536"); tw.Set("AP_MAG", T["mag"]); tw.Execute("CMD_SCANRATE%d" % rate)
WD0 = tw.Get("AP_WD", 0)[1]
hs = np.arange(H[1], H[0] - 1e-9, -step); wds = WD0 - hs * 1e-6
st = []; c0 = s.clock_s; t0 = time.time()
for wd in wds:
    tw.Set("AP_WD", float(wd)); st.append(grab(tw).astype(np.uint8))
dt = (s.clock_s - c0) / len(wds)
L = last_truth(tw, ("wd_true_m",))
np.savez_compressed(f"{SCRATCH}/stack_{task}_{seed}_r{rate}.npz", stack=np.array(st), wds=wds, WD0=WD0,
                    wd_true=np.asarray(L["wd_true_m"]), wd_offset=float(L.get("wd_offset_m", 0.0)), clock_per_frame=dt)
print(task, "frames", len(wds), "instrument s/frame %.2f" % dt, "wall %.0f s" % (time.time() - t0), "offset um %.2f" % (L.get("wd_offset_m", 0) * 1e6),
      "h_true range %.1f..%.1f" % ((-(np.asarray(L['wd_true_m']) - WD0) * 1e6).min(), (-(np.asarray(L['wd_true_m']) - WD0) * 1e6).max()))
