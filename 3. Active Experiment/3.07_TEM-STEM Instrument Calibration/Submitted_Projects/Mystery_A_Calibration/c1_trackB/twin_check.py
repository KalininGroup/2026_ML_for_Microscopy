"""Track B step 3b: is my direct fit the same as fitting through the twin?

Render TEM-view Si [011] at the real settings (300 kV, nominal L 478 mm) with known profiles, run the
same direct fit (si_fit.run_frame) on the twin pattern, and check the profile comes back. If it does,
the direct fit on the real pattern is equivalent to a twin fit, with the twin's own conventions.
Also saves the twin pattern at the fitted profile for compare.py (cache/trackB/twin_si.npz).
Run from the repo root (PYTHONPATH as in README): python c1_trackB/twin_check.py
"""
import json, sys
import numpy as np
sys.path.insert(0, "c1_twin"); sys.path.insert(0, "c1_trackB")
import synth
from si_fit import run_frame

KV, LNOM, ZONE = 300, 478.0, [0, 1, 1]
LAM = 12.2643 / np.sqrt(KV * 1e3 * (1 + 0.97845e-6 * KV * 1e3))  # A, relativistic


def render(cam, e, ang, dose=1e6):
    t = synth.tem(); p = dict(synth.base_profile()); p.update(camLCal=cam, ellip=e, ellipAng=ang)
    t.set_profile(p)
    t.set(mode="diff", specimen="si", kV=KV, camera_length_mm=LNOM, zone_axis=ZONE, dose=dose)
    a = t.acquire()
    return np.asarray(a["pattern"], float), dict(a.calibration)


if __name__ == "__main__":
    fit = json.load(open("c1_trackB/si_direct.json"))
    cam, e, ang = fit["par"][2:5]
    k_nom = 44.0 / (LNOM * LAM) / 256          # sim.js resampleDiff with camLCal = 1
    rows = []
    for truth in [(1.0, 0.0, 0.0), (cam, e, ang), (0.97, 0.03, -30.0)]:
        img, cal = render(*truth)
        r, _, _ = run_frame(img, k_nom, gmax=2.0, zone=tuple(ZONE), verbose=False)
        est = r["par"][2:5]
        rows.append(dict(truth=truth, est=est, rms_px=r["rms_px"], n_matched=r["n_matched"], n_spots=r["n_spots"]))
        print(f"truth camLCal {truth[0]:.4f} ellip {truth[1]:.4f} ang {truth[2]:7.2f} -> est {est[0]:.4f} {est[1]:.4f} {est[2]:7.2f}"
              f"  rms {r['rms_px']:.3f} px  matched {r['n_matched']}/{r['n_spots']}  (twin k/px {cal.get('k_per_px_invA'):.6f}, nominal {k_nom:.6f})")
        if truth[0] == cam:
            np.savez_compressed("cache/trackB/twin_si.npz", pattern=img, k_per_px_invA=float(cal["k_per_px_invA"]), k_nom=k_nom)
    json.dump(rows, open("c1_trackB/twin_check.json", "w"), indent=1, default=float)
