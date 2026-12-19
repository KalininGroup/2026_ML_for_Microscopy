"""S1 focus pairs with a separate condenser setting for the final exposure."""

import numpy as np

from sem_s1.analytical.model import fit
from sem_s1.common import S1, get, grab_img
from sem_s1.solvers.analytical_rose import _frames
from sem_s1.twin_constants import STIG_M, set_mag_for_pixel

# Calibration on the 20 um aperture. Condenser excitation, scan rate.
EXPOSURE = {
    "S1-a": (6.7266, 2),
    "S1-b": (6.3602, 1),
    "S1-c": (6.7266, 1),
}


def solve(twin, task):
    target = S1[task]
    if int(float(get(twin, "DP_APERTURE"))) != 0:
        twin.Set("DP_APERTURE", 0)
    twin.Set("DP_IMAGE_STORE", "512 * 384")
    twin.Execute("CMD_SCANRATE1")
    alpha = float(get(twin, "AP_TWIN_ALPHA"))
    cs = float(get(twin, "AP_TWIN_CS"))
    wd = float(get(twin, "AP_WD"))
    coarse = _frames(twin, 20e-9, alpha, [wd - 6e-6, wd + 6e-6])
    (w1, _, _), _, _ = fit(coarse, wd, 16e-6, fit_astig=False, n_grid=161)

    px = 4e-9 if task == "S1-b" else 3e-9
    fine = _frames(twin, px, alpha, [w1 - 0.6e-6, w1 + 0.6e-6])
    (w2, ax, ay), _, _ = fit(fine, w1, 1.2e-6, n_grid=49)
    guard = abs(w2 - w1) > 0.45e-6 or np.hypot(ax, ay) > 0.70e-6
    if guard:
        _frames(twin, px, alpha, [w2 - 0.35e-6, w2 + 0.35e-6], fine)
        (w2, ax, ay), _, _ = fit(fine, w2, 0.8e-6, n_grid=33)

    delta = np.linalg.solve(STIG_M, 2e6 * np.array([ax, ay]))
    for axis, change in zip(("AP_STIG_X", "AP_STIG_Y"), delta):
        twin.Set(axis, float(get(twin, axis)) + float(change))

    condenser, rate = EXPOSURE[task]
    twin.Set("AP_TWIN_CONDENSER", condenser)
    new_alpha = float(get(twin, "AP_TWIN_ALPHA"))
    new_cs = float(get(twin, "AP_TWIN_CS"))
    final_wd = w2 + 0.5 * (cs * alpha**2 - new_cs * new_alpha**2)
    twin.Set("AP_WD", final_wd)
    twin.Set("DP_IMAGE_STORE", target["store_name"])
    set_mag_for_pixel(twin, target["target_nm"] / 2.1 * 1e-9, target["width"])
    twin.Execute("CMD_SCANRATE%d" % rate)
    grab_img(twin)
    return dict(guard=int(guard), w_coarse=w1, w0=w2, wd=final_wd,
                A_est_um=[ax*1e6, ay*1e6], rate=rate,
                current_nA=get(twin, "AP_IPROBE") * 1e9, alpha=new_alpha)
