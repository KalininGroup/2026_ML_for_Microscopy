"""3.23 S3 baseline on option B (harness), scored with score_s3. usage: TASK SEED
(1) HONEST: a flat plane at z = 0 over the field (no information used).
(2) HONEST: top-view aBSD shape-from-shading, gains from whole-image segment means, slope scale fixed at 1 (no truth).
(3) ORGANISERS' EXAMPLE (uses practice truth for the flat mask and slope scale): shape from shading.
(4) UPPER BOUNDS from truth: true top-view heights; true points of 4 tilt views."""
import sys, time, os, tempfile, math
import numpy as np
from scipy.ndimage import gaussian_filter, laplace, uniform_filter
from mlm3.sem import open_session, grab, last_truth, set_kv, image_angle_deg, view_to_region
from mlm3.sem.score import score_s3, S3_TASKS, heightmap_mesh

TASK, SEED = sys.argv[1], int(sys.argv[2])
os.chdir(tempfile.mkdtemp(prefix="s3_"))
w0 = time.time()
s = open_session(TASK, SEED, prefer="harness"); twin = s.twin; T = S3_TASKS[TASK]
FIELD_UM = 1.3 * T["roi_um"]
set_kv(twin, 5.0); twin.Set("DP_IMAGE_STORE", "512 * 384")
twin.Set("AP_MAG", 1003.4e-3 / (FIELD_UM * 1e-6)); twin.Execute("CMD_SCANRATE5")
PX_UM = twin.Get("AP_PIXEL_SIZE", 0)[1] * 1e6; ANGLE = image_angle_deg(twin)

def sharpness(im):
    f = uniform_filter(im.astype(float), 2); return float(np.mean(laplace(f) ** 2) / (f.mean() + 1))
s.goto_region(0)
wd0 = twin.Get("AP_WD", 0)[1]; d_um = np.linspace(-8, 8, 9)
sh = []
for d in d_um:
    twin.Set("AP_WD", wd0 + d * 1e-6); sh.append(sharpness(grab(twin)))
k = int(np.clip(np.argmax(sh), 1, len(sh) - 2)); a, b, c = sh[k - 1], sh[k], sh[k + 1]
CORR = (d_um[k] + 0.5 * (a - c) / (a - 2 * b + c) * (d_um[1] - d_um[0])) * 1e-6
views = {}
for tilt, rot in ((0, 0), (30, 0), (60, 0), (45, 90)):
    s.goto_region(tilt, rot, wd_correction_m=CORR)
    grab(twin); L = last_truth(twin, ("height_nm", "world_nm"))
    views[(tilt, rot)] = dict(h=L["height_nm"] * 1e-3, stage=L["stage"])
s.goto_region(0, wd_correction_m=CORR); twin.Set("DP_DETECTOR_TYPE", "aBSD")
seg = {}
for n in "ABCD":
    twin.Set("DP_ABSD_SEGMENT", n); seg[n] = grab(twin).astype(float)
Lt = last_truth(twin, ("normal", "height_nm")); nrm, hh = Lt["normal"], Lt["height_nm"]
ph = math.radians(ANGLE)

def frankot_chellappa(p, q):
    H, W = p.shape
    WX, WY = np.meshgrid(np.fft.fftfreq(W) * 2 * np.pi, np.fft.fftfreq(H) * 2 * np.pi)
    d = WX ** 2 + WY ** 2; d[0, 0] = 1
    Z = (-1j * WX * np.fft.fft2(p) - 1j * WY * np.fft.fft2(q)) / d; Z[0, 0] = 0
    return np.real(np.fft.ifft2(Z))

def sfs(g, use_truth_scale):
    c = {n: seg[n] / gi for n, gi in zip("ABCD", g)}
    tot = gaussian_filter(sum(c.values()), 1) + 1e-6
    sx = gaussian_filter(c["A"] + c["D"] - c["B"] - c["C"], 1) / tot
    sy = gaussian_filter(c["A"] + c["B"] - c["C"] - c["D"], 1) / tot
    su, sv = math.cos(ph) * sx + math.sin(ph) * sy, -math.sin(ph) * sx + math.cos(ph) * sy
    ku = kv_ = 1.0
    if use_truth_scale:
        nz = np.clip(nrm[..., 2], 0.2, 1); tx, ty = -nrm[..., 0] / nz, -nrm[..., 1] / nz
        tu, tv = math.cos(ph) * tx + math.sin(ph) * ty, -math.sin(ph) * tx + math.cos(ph) * ty
        ku, kv_ = np.sum(su * tu) / np.sum(su * su), np.sum(sv * tv) / np.sum(sv * sv)
    h = frankot_chellappa(ku * su, -kv_ * sv) * PX_UM
    return h - np.percentile(h, 5)

t_inst = s.clock_s
def run(name, write):
    f = name + ".ply"; write(f); r = score_s3(s, f)
    print("%-44s" % name, {k: round(v, 3) for k, v in r.items() if k in ("f_score", "precision", "recall", "score")}, flush=True)
g_honest = np.array([seg[n].mean() for n in "ABCD"]); g_honest /= g_honest.mean()
flat = (nrm[..., 2] > 0.995) & (hh <= np.percentile(hh, 30))
g_truth = np.array([seg[n][flat].mean() for n in "ABCD"]); g_truth /= g_truth.mean()
print(TASK, "seed", SEED, "| acquisition wall %.0f s, instrument time %.0f s" % (time.time() - w0, t_inst), flush=True)
run("honest_flat_plane", lambda f: heightmap_mesh(np.zeros_like(hh), PX_UM, f, angle_deg=ANGLE))
run("honest_sfs_no_truth", lambda f: heightmap_mesh(sfs(g_honest, False), PX_UM, f, angle_deg=ANGLE))
run("organisers_sfs_truth_calibrated", lambda f: heightmap_mesh(sfs(g_truth, True), PX_UM, f, angle_deg=ANGLE))
run("upper_bound_true_top_heights", lambda f: heightmap_mesh(views[(0, 0)]["h"], PX_UM, f, angle_deg=ANGLE))
from sem_twin import scene3d
pts = np.concatenate([view_to_region(v["h"], PX_UM, (v["stage"]["x"] * 1e3, v["stage"]["y"] * 1e3), key[0], key[1],
                                     s.pivot_mm(), s.roi_um, ANGLE).reshape(-1, 3) for key, v in views.items()])
run("upper_bound_true_points_4_views", lambda f: scene3d.save_ply(f, pts))
print("total wall %.0f s" % (time.time() - w0))
