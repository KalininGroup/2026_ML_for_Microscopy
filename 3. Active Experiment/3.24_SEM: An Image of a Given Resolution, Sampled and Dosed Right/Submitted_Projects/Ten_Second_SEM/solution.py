"""Challenge 3.24, S1: one GeminiSEM image at a given resolution, sampled at Nyquist, with just enough dose.

Choices made in advance from the instrument model (twin.TwinColumn, allowed): an aperture and probe current that
give a probe well inside the target with a wide focus window and a large current. On the microscope, only fast
frames (62 ns dwell, 512 x 384, about 0.08 s each): a coarse and a fine through-focus series, then stigmator X, Y and
focus refined by parabola fits of an image-sharpness score. The scored frame uses the shortest dwell whose expected
gold / carbon CNR clears 5 with a margin. Every search step is one entry in PASSES; the loop below runs them all.
"""
import numpy as np

from mlm3.sem import grab, set_kv
from mlm3.sem.score import S1_TASKS

# --- settings: per task, from the TwinColumn survey (README) ---
SETUP = {
    "S1-a": dict(aperture=2, current_A=1.9e-9),     # 10 um, d50 1.3 nm, focus window ~1.0 um
    "S1-b": dict(aperture=0, current_A=3.8e-9),     # 20 um at 5 kV: d50 0.9 nm, focus window ~0.7 um for 4 nm
    "S1-c": dict(aperture=0, current_A=7.7e-9),     # 20 um at 15 kV: d50 0.65 nm; 10 nm leaves a wide window
}
FOCUS_STORE = "512 * 384"
FAST_RATE = 0
# dose model: CNR measured 1.68 at 1.9 nA and 62 ns dwell (15 kV, InLens); CNR grows as sqrt(current x dwell)
CNR_REF, I_REF, DWELL_REF = 1.68, 1.9e-9, 6.17e-8
CNR_GOAL = {"S1-a": 7.5, "S1-b": 7.0, "S1-c": 9.0}
DWELLS = [6.17e-8, 1.2e-7, 2.16e-7, 4.15e-7, 8.15e-7, 1.61e-6, 3.21e-6, 6.4e-6, 1.28e-5, 2.56e-5]   # scan rates 0-9


def solve_s1(session):
    twin = session.twin
    task = session.task
    T = S1_TASKS[task]
    S = SETUP[task]
    tgt = T["target_nm"] * 1e-9

    # --- beam ---
    if abs(float(twin.Get("AP_ACTUALKV", 0)[1]) / 1e3 - T["eht_kv"]) > 0.01:
        set_kv(twin, T["eht_kv"])
    twin.Set("DP_APERTURE", S["aperture"])
    twin.Set("AP_IPROBE", S["current_A"])
    twin.Set("DP_IMAGE_STORE", FOCUS_STORE)
    twin.Execute("CMD_SCANRATE%d" % FAST_RATE)

    # --- search passes: (knob, offsets around the present value, pixel size for the frames) ---
    # focus windows scale with the target; the stigmator steps are in % (0.5-0.8 um of line focus per %)
    k = min(T["target_nm"] / 2.0, 2.0)                # coarser targets: wider windows, capped
    passes = [("AP_WD", np.arange(-12, 12.1, 3) * 1e-6 * k, 6e-9 * k),
              ("AP_WD", np.arange(-1.6, 1.61, 0.4) * 1e-6 * k, 1.5e-9 * k),
              ("AP_STIG_X", np.arange(-4, 4.1, 2.0), 1.5e-9 * k),
              ("AP_STIG_Y", np.arange(-4, 4.1, 2.0), 1.5e-9 * k),
              ("AP_WD", np.arange(-0.8, 0.81, 0.4) * 1e-6 * k, 1.0e-9 * k),
              ("AP_STIG_X", np.arange(-1.0, 1.01, 0.5), 1.0e-9 * k),
              ("AP_STIG_Y", np.arange(-1.0, 1.01, 0.5), 1.0e-9 * k),
              ("AP_WD", np.arange(-0.4, 0.41, 0.2) * 1e-6 * k, 0.7e-9 * k),
              ("AP_STIG_X", np.arange(-0.4, 0.41, 0.2), 0.7e-9 * k),
              ("AP_STIG_Y", np.arange(-0.4, 0.41, 0.2), 0.7e-9 * k),
              ("AP_WD", np.arange(-0.3, 0.31, 0.1) * 1e-6 * k, 0.7e-9 * k)]
    for knob, offs, px in passes:
        twin.Set("AP_MAG", 1003.4e-3 / (512 * px))
        x0 = float(twin.Get(knob, 0)[1])
        # a pass whose best value lies on the edge of its window moves the window there and runs again (3 times at most)
        for attempt in range(3):
            sh = []
            for o in offs:
                twin.Set(knob, float(x0 + o))
                im = grab(twin).astype(float)
                g = np.abs(np.fft.fft2((im - im.mean()) / max(im.mean(), 1.0))) ** 2
                kk = np.hypot(np.fft.fftfreq(im.shape[0])[:, None], np.fft.fftfreq(im.shape[1])[None, :])
                sh.append(g[(kk > 0.02) & (kk < 0.2)].sum() / g[kk > 0.4].sum())
            sh = np.array(sh)
            j = int(np.argmax(sh))
            if 0 < j < len(sh) - 1 or attempt == 2:
                break
            x0 = x0 + offs[j]
        i = int(np.clip(j, 1, len(sh) - 2))
        a, b, c = sh[i - 1], sh[i], sh[i + 1]
        den = a - 2 * b + c
        step = offs[1] - offs[0]
        best = offs[i] + (float(np.clip(0.5 * (a - c) / den, -1, 1)) * step if den < 0 else 0.0)
        twin.Set(knob, float(x0 + best))

    # --- the scored frame: pixel = target / 2.5, the shortest dwell that reaches the CNR goal ---
    store = ["1024 * 768", "512 * 384", "2048 * 1536"][T["store"]]
    width = int(store.split("*")[0])
    twin.Set("DP_IMAGE_STORE", store)
    twin.Set("AP_MAG", 1003.4e-3 / (width * tgt / 2.5))
    current = float(twin.Get("AP_IPROBE", 0)[1])
    need = DWELL_REF * (CNR_GOAL[task] / CNR_REF) ** 2 * (I_REF / current)
    rate = next((r for r, d in enumerate(DWELLS) if d >= need), len(DWELLS) - 1)
    twin.Execute("CMD_SCANRATE%d" % rate)
    grab(twin)                                     # the last grabbed frame is scored
