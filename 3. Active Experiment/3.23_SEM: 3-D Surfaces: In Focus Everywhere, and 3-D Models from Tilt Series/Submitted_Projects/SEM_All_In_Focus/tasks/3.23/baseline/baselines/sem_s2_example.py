"""3.23 S2 baseline: the organisers' example.ipynb focus stack verbatim (20 um aperture, frames DOF/2 apart, Laplacian
sharpness per pixel, median-filtered argmax -> height), option B (harness), scored with score_s2. usage: TASK SEED"""
import sys, time, os, tempfile
import numpy as np
from scipy.ndimage import uniform_filter, laplace, median_filter
from mlm3.sem import open_session, grab
from mlm3.sem.score import score_s2, S2_TASKS

TASK, SEED = sys.argv[1], int(sys.argv[2])
os.chdir(tempfile.mkdtemp(prefix="s2_"))
w0 = time.time()
HEIGHTS_UM = {"tin_balls": (-2.0, 12.0), "paper": (-12.0, 72.0)}[S2_TASKS[TASK]["specimen"]]
s = open_session(TASK, SEED, prefer="harness"); twin = s.twin; T = S2_TASKS[TASK]
twin.Set("DP_IMAGE_STORE", ["1024 * 768", "512 * 384", "2048 * 1536"][T["store"]]); twin.Set("AP_MAG", T["mag"])
twin.Execute("CMD_SCANRATE5")
WD0 = twin.Get("AP_WD", 0)[1]

def dof_um(ap, target_nm, zmax=1e-3):
    total = 0.0
    for sgn in (1, -1):
        lo, hi = 0.0, zmax
        d = lambda z: twin.TwinColumn({"aperture": ap, "defocus_nm": sgn * z * 1e9})["d50_nm"]
        if d(hi) <= target_nm:
            total += hi; continue
        for _ in range(18):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if d(mid) <= target_nm else (lo, mid)
        total += lo
    return total * 1e6

dof = dof_um(0, T["target_nm"]); twin.Set("DP_APERTURE", 0)
step_um = max(1.0, dof / 2)
heights = np.arange(HEIGHTS_UM[1], HEIGHTS_UM[0] - 1e-9, -step_um)
wds = WD0 - heights * 1e-6
stack = []
for wd in wds:
    twin.Set("AP_WD", wd); stack.append(grab(twin).astype(float))
stack = np.array(stack)
sharp = np.array([uniform_filter(laplace(uniform_filter(f, 2))**2, 25) / (uniform_filter(f, 25) + 1) for f in stack])
k = median_filter(np.argmax(sharp, axis=0), 15)
wd_px = wds[k]; height = (WD0 - wd_px) * 1e6
twin.Set("AP_WD", float(np.median(wd_px))); grab(twin)
print(TASK, "seed", SEED, "| DOF %.1f um, %d frames %.1f um apart | wall %.0f s |" % (dof, len(wds), step_um, time.time() - w0),
      score_s2(s, height, wd_px * 1e3))
