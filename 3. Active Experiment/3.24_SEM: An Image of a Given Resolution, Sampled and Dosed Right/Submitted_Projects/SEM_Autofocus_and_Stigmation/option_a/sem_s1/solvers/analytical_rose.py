"""Baseline S1 controller: three coarse and three fine focus frames, Rose-criterion dwell from the measured current.

Kept as the reference the submission (rose_adaptive) is compared with; experiments/ reuse its solve(plan=...).
"""
import numpy as np

from sem_s1.analytical.model import Frames, fit
from sem_s1.common import E, S1, get, grab_img
from sem_s1.twin_constants import SCAN_DWELL, STIG_M, set_mag_for_pixel


K_TASK = {"S1-a": 0.030, "S1-b": 0.044, "S1-c": 0.0416}
CNR_MARGIN = 1.15
PLAN = {
    "S1-a": dict(hc=False, px_fine=2e-9, fine=(-0.6, 0.0, 0.6)),
    "S1-b": dict(hc=False, px_fine=2e-9, fine=(-0.6, 0.0, 0.6)),
    "S1-c": dict(hc=True, px_fine=4e-9, fine=(-0.6, 0.0, 0.6)),
}
COARSE = (-8.0, 0.0, 8.0)
FOCUS_RATE = 1


def _frames(twin, px, alpha, wds, fr=None, dA=(0.0, 0.0)):
    set_mag_for_pixel(twin, px, 512)
    fr = fr or Frames(px, alpha)
    for w in wds:
        twin.Set("AP_WD", float(w))
        fr.add(grab_img(twin), w, dA)
    return fr


def solve(twin, task, plan=None):
    T = S1[task]
    P = dict(PLAN[task], **(plan or {}))
    kv = T["eht_kv"]
    if int(float(get(twin, "DP_APERTURE"))) != 0:
        twin.Set("DP_APERTURE", 0)
    if P["hc"]:
        twin.Set("DP_HIGH_CURRENT", "On")
    twin.Set("DP_IMAGE_STORE", "512 * 384")
    twin.Execute("CMD_SCANRATE%d" % FOCUS_RATE)
    alpha = float(get(twin, "AP_TWIN_ALPHA"))
    cs = float(get(twin, "AP_TWIN_CS"))
    wd0 = float(get(twin, "AP_WD"))

    fr = _frames(twin, 20e-9, alpha, [wd0 + o * 1e-6 for o in P.get("coarse", COARSE)])
    (w1, _, _), _, _ = fit(fr, wd0, 16e-6, fit_astig=False, n_grid=161)

    fr2 = _frames(twin, P["px_fine"], alpha, [w1 + o * 1e-6 for o in P["fine"]])
    (w2, ax, ay), cov, _ = fit(fr2, w1, 1.2e-6, fit_astig=True, n_grid=49)


    guard = 0
    if abs(w2 - w1) > 0.45e-6:
        guard = 1
        _frames(twin, P["px_fine"], alpha, [w2 - 0.3e-6, w2 + 0.3e-6], fr2)
        (w2, ax, ay), cov, _ = fit(fr2, w2, 0.6e-6, fit_astig=True, n_grid=25, a_max=0.5e-6, a0=(ax, ay))

    s0 = np.array([float(get(twin, "AP_STIG_X")), float(get(twin, "AP_STIG_Y"))])
    s1 = s0 + np.linalg.solve(STIG_M, 2e6 * np.array([ax, ay]))
    twin.Set("AP_STIG_X", float(s1[0])); twin.Set("AP_STIG_Y", float(s1[1]))

    wd_final = w2 + P.get("cs_frac", 0.5) * cs * alpha ** 2
    twin.Set("AP_WD", float(wd_final))

    twin.Set("DP_IMAGE_STORE", T["store_name"])
    set_mag_for_pixel(twin, T["target_nm"] / 2.4 * 1e-9, T["width"])
    I = float(get(twin, "AP_IPROBE"))
    n_req = (5.0 * CNR_MARGIN / K_TASK[task]) ** 2
    dwell_req = n_req * E / max(I, 1e-15)
    rate = next((r for r, d in enumerate(SCAN_DWELL) if d >= dwell_req), len(SCAN_DWELL) - 1)
    twin.Execute("CMD_SCANRATE%d" % rate)
    grab_img(twin)
    return dict(guard=guard, w_coarse=float(w1), wd=float(wd_final), w0=float(w2), A_est_um=[ax * 1e6, ay * 1e6],
                stig=[float(v) for v in s1], rate=rate, current_nA=I * 1e9, alpha=alpha)
