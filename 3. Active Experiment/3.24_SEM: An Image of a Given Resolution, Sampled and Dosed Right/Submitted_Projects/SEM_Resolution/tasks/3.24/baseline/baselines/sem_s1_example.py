"""3.24 baseline: the organisers' example.ipynb pipeline verbatim (20 um aperture, 50 pA, coarse+fine focus series,
5x5 stigmator grid, pixel = target/2.5, scan rate 9), on option B (harness), scored with score_s1.
usage: sem_s1_example.py TASK SEED"""
import sys, time, os, tempfile
import numpy as np
from mlm3.sem import open_session, grab
from mlm3.sem.score import score_s1, S1_TASKS

TASK, SEED = sys.argv[1], int(sys.argv[2])
os.chdir(tempfile.mkdtemp(prefix="s1_"))           # grab() writes tif files to the cwd
w0 = time.time()
s = open_session(TASK, SEED, prefer="harness"); twin = s.twin
T = S1_TASKS[TASK]
store = {0: "1024 * 768", 2: "2048 * 1536"}[T["store"]]
twin.Set("DP_APERTURE", 0); twin.Set("AP_IPROBE", 50e-12)
twin.Set("DP_IMAGE_STORE", "512 * 384"); twin.Set("AP_MAG", 300000.0); twin.Execute("CMD_SCANRATE6")

def sharpness(im):
    im = im.astype(float); g = np.abs(np.fft.fft2((im - im.mean()) / max(im.mean(), 1)))**2
    k = np.hypot(np.fft.fftfreq(im.shape[0])[:, None], np.fft.fftfreq(im.shape[1])[None, :])
    return g[(k > 0.02) & (k < 0.2)].sum() / g[k > 0.4].sum()

def focus_series(wds):
    sh = []
    for wd in wds:
        twin.Set("AP_WD", wd); sh.append(sharpness(grab(twin)))
    k = int(np.clip(np.argmax(sh), 1, len(sh) - 2)); a, b, c = sh[k - 1], sh[k], sh[k + 1]
    return wds[k] + 0.5 * (a - c) / (a - 2 * b + c) * (wds[1] - wds[0])

wd0 = twin.Get("AP_WD", 0)[1]
best = focus_series(wd0 + np.arange(-12e-6, 12.1e-6, 3e-6))
twin.Set("AP_MAG", 1000000.0)
best = focus_series(best + np.arange(-1.5e-6, 1.51e-6, 0.3e-6)); twin.Set("AP_WD", best)
best_s, best_v = (0.0, 0.0), -1
x0, y0 = twin.Get("AP_STIG_X", 0)[1], twin.Get("AP_STIG_Y", 0)[1]
for dx in (-2.0, -1.0, 0.0, 1.0, 2.0):
    for dy in (-2.0, -1.0, 0.0, 1.0, 2.0):
        twin.Set("AP_STIG_X", x0 + dx); twin.Set("AP_STIG_Y", y0 + dy); v = sharpness(grab(twin))
        if v > best_v: best_s, best_v = (x0 + dx, y0 + dy), v
twin.Set("AP_STIG_X", best_s[0]); twin.Set("AP_STIG_Y", best_s[1])
n = int(store.split()[0])
twin.Set("DP_IMAGE_STORE", store); twin.Set("AP_MAG", 1003.4e-3 / (n * T["target_nm"] / 2.5 * 1e-9))
twin.Execute("CMD_SCANRATE9")
grab(twin, "s1_candidate.tif")
r = score_s1(s)
print(TASK, "seed", SEED, "| wall %.1f s |" % (time.time() - w0), r)
