"""Challenge 3.24: template solution (the example notebook's baseline, from images only). Copy it and replace the body.

It shows the interface, not a good solution: on option A it passes S1-a on about half the practice seeds (the others
end just above 2 nm); robust focusing and stigmation from images, and a short instrument time, are the task.

Check it as the organisers run it:

    python sem_resolution_dose/evaluate.py --solution sem_resolution_dose/solution.py --task S1-a --seeds 3 7 12 --stage-errors

Rules (README, "Final evaluation"): SmartSEM calls on ``session.twin``, the probe-current read-back, the instrument model
(``TwinColumn``, ``AP_TWIN_*``) and the alignments (``AP_APERTURE_ALIGN_X/Y``, ``AP_STIG_ALIGN_X/Y``); no truth, no
``TwinProbe``, no auto functions. The last grabbed frame is scored: grab the final image last.
"""
import numpy as np

from mlm3.sem import grab, set_kv
from mlm3.sem.score import S1_TASKS


def sharpness(im):
    """Specimen power at low-mid spatial frequencies over the white shot-noise floor at the highest ones."""
    im = im.astype(float)
    g = np.abs(np.fft.fft2((im - im.mean()) / max(im.mean(), 1))) ** 2
    k = np.hypot(np.fft.fftfreq(im.shape[0])[:, None], np.fft.fftfreq(im.shape[1])[None, :])
    return g[(k > 0.02) & (k < 0.2)].sum() / g[k > 0.4].sum()


def focus_series(twin, wds):
    sh = []
    for wd in wds:
        twin.Set("AP_WD", float(wd)); sh.append(sharpness(grab(twin)))
    k = int(np.clip(np.argmax(sh), 1, len(sh) - 2))
    a, b, c = sh[k - 1], sh[k], sh[k + 1]
    den = a - 2 * b + c
    return wds[k] + (0.5 * (a - c) / den * (wds[1] - wds[0]) if den else 0.0)     # parabola through the peak


def solve_s1(session):
    twin = session.twin
    T = S1_TASKS[session.task]
    if abs(float(twin.Get("AP_ACTUALKV", 0)[1]) / 1e3 - T["eht_kv"]) > 0.01:
        set_kv(twin, T["eht_kv"])
    twin.Set("DP_APERTURE", 0)                                   # 20 um aperture
    twin.Set("AP_IPROBE", 50e-12)                                # 50 pA: the condenser follows
    # focus: coarse, then fine
    twin.Set("DP_IMAGE_STORE", "512 * 384"); twin.Set("AP_MAG", 300000.0); twin.Execute("CMD_SCANRATE6")
    wd0 = float(twin.Get("AP_WD", 0)[1])
    best = focus_series(twin, wd0 + np.arange(-12e-6, 12.1e-6, 3e-6))
    twin.Set("AP_MAG", 1000000.0)
    best = focus_series(twin, best + np.arange(-1.5e-6, 1.51e-6, 0.3e-6))
    twin.Set("AP_WD", float(best))
    # stigmation and focus in 3 passes, the pixels shrinking with the steps down to 0.5 nm (below the target)
    for step, dwd, px in ((2.5, 0.8e-6, 2e-9), (1.0, 0.4e-6, 1e-9), (0.4, 0.15e-6, 0.5e-9)):
        # stigmator step (%), focus step (m), pixel (m)
        twin.Set("AP_MAG", 1003.4e-3 / (512 * px))
        x0, y0 = float(twin.Get("AP_STIG_X", 0)[1]), float(twin.Get("AP_STIG_Y", 0)[1])
        best_s, best_v = (x0, y0), -1.0
        for dx in (-2, -1, 0, 1, 2):
            for dy in (-2, -1, 0, 1, 2):
                twin.Set("AP_STIG_X", x0 + dx * step); twin.Set("AP_STIG_Y", y0 + dy * step)
                v = sharpness(grab(twin))
                if v > best_v:
                    best_s, best_v = (x0 + dx * step, y0 + dy * step), v
        twin.Set("AP_STIG_X", best_s[0]); twin.Set("AP_STIG_Y", best_s[1])
        best = focus_series(twin, best + np.arange(-4, 4.1, 1) * dwd)
        twin.Set("AP_WD", float(best))
    # the scored image: pixel = target / 2.5 (Nyquist window target / 3 ... target / 2), slow enough for the dose
    store = ["1024 * 768", "512 * 384", "2048 * 1536"][T["store"]]
    width = int(store.split("*")[0])
    twin.Set("DP_IMAGE_STORE", store)
    twin.Set("AP_MAG", 1003.4e-3 / (width * T["target_nm"] / 2.5 * 1e-9))
    twin.Execute("CMD_SCANRATE9")
    grab(twin)                                                    # the last grabbed frame is scored
