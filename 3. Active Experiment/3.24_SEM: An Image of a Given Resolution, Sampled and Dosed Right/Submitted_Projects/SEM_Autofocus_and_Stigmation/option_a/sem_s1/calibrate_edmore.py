"""Calibrate the alpha(probe current) table of the EDMORE twin profile from images.

On the EDMORE SEM twin (option A) the convergence semi-angle changes with the probe current, and a new
session keeps the current of the previous one. The controller therefore reads AP_IPROBE (a real SmartSEM
parameter) and looks alpha up in `alpha_vs_current` of the profile. This script measures that table:
for each beam energy and current, frames at known WD offsets give alpha by `focus_a.fit_alpha`
(first around the start WD, then around the focus found). The twin's own AP_TWIN_ALPHA is printed for
comparison only; it is not used.

  python -m sem_s1.calibrate_edmore --port 8300 --seeds 0-3
"""
import argparse
import json

import numpy as np

from sem_s1.focus_a import UM, NM, acquire, fit_alpha
from sem_s1.profile import load_instrument
from sem_s1.scope import Scope

RESET = ("AP_STIG_X", "AP_STIG_Y", "AP_APERTURE_ALIGN_X", "AP_APERTURE_ALIGN_Y", "AP_STIG_ALIGN_X", "AP_STIG_ALIGN_Y")


def measure_alpha(scope, current_a, rate=4):
    """alpha (rad) near focus on an aligned column, and the current read back.

    1. five frames at -6..+6 um around the start WD: WD and astigmatism (fit_alpha); the +-6 um frames
       also centre the objective aperture (align.align_aperture, independent of alpha)
    2. cancel the astigmatism, five frames at -3..+3 um around the focus: refined WD and astigmatism
    3. cancel the residual astigmatism, five frames at -3..+3 um: alpha
    """
    from sem_s1 import align
    tool = scope.tool
    if int(float(scope.get_text("DP_APERTURE"))) != tool["aperture_index"]:
        scope.set("DP_APERTURE", tool["aperture_index"])
    scope.set("DP_IMAGE_STORE", tool["focus_store"])
    scope.set("AP_IPROBE", current_a)
    scope.scan_rate(rate)
    centre = scope.get("AP_WD")
    scope.record = []
    _, wd, A = fit_alpha(acquire(scope, centre, (-6, -3, 0, 3, 6), 20), centre, 20 * NM)
    align.align_aperture(scope, [scope.record[0], scope.record[4]])
    scope.record = None
    for _ in range(2):
        scope.add_stigmation(-A)
        alpha, wd, A = fit_alpha(acquire(scope, wd, (-3, -1.5, 0, 1.5, 3), 8), wd, 8 * NM)
    return alpha, scope.get("AP_IPROBE")


def main():
    from mlm3.sem import open_session
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8300)
    ap.add_argument("--seeds", default="0-3")
    ap.add_argument("--currents-na", default="0.34,0.62,1,2,4,8,11")
    a = ap.parse_args()
    lo, hi = (int(v) for v in a.seeds.split("-"))
    tool = load_instrument("gemini500_edmore.yaml")
    table = {}
    for task, kv in (("S1-a", 15.0), ("S1-b", 5.0)):
        rows = []
        for i_na in (float(v) for v in a.currents_na.split(",")):
            vals = []
            for seed in range(lo, hi + 1):
                s = open_session(task, seed, prefer="edmore", port=a.port)
                for n in RESET:
                    s.twin.Set(n, 0.0)
                scope = Scope(s.twin, tool)
                try:
                    alpha, i_read = measure_alpha(scope, i_na * NM)
                except Exception as ex:                     # current above the tool limit, or no signal
                    print("%s %.2f nA seed %d: skipped (%s)" % (task, i_na, seed, ex), flush=True)
                    continue
                truth = float(np.atleast_1d(s.twin.Get("AP_TWIN_ALPHA", 0))[-1])    # comparison only
                print("%s %4.1f kV I %.3g nA seed %d: alpha %.4g mrad (twin %.4g)"
                      % (task, kv, i_read / NM, seed, alpha * 1e3, truth * 1e3), flush=True)
                vals.append((i_read, alpha))
            if vals:
                rows.append([float(np.median([v[0] for v in vals])), float(np.median([v[1] for v in vals]))])
        table[kv] = rows
    print(json.dumps({"alpha_vs_current": table}))


if __name__ == "__main__":
    main()
