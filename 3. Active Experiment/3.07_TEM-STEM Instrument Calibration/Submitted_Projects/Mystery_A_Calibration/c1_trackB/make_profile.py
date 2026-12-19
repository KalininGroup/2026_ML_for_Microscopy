"""Track B step 6: write the fitted profile (tem-view-profile/1) and its uncertainty budget.

Only camLCal, ellip, ellipAng are constrained by a diffraction pattern; every other field is the 300 kV
Schottky preset (cryo300) and is NOT fitted. Run from the repo root after si_fit, twin_check, mnte_check:
python c1_trackB/make_profile.py -> c1_trackB/trackB.profile.json, c1_trackB/trackB_uncertainty.json
"""
import json
import numpy as np

si = json.load(open("c1_trackB/si_direct.json"))
tw = json.load(open("c1_trackB/twin_check.json"))
mn = json.load(open("c1_trackB/mnte_check.json"))
p0, p1 = np.array(si["par"]), np.array(si["frame1"]["par"])
names = ["camLCal", "ellip", "ellipAng"]
val = dict(zip(names, p0[2:5]))
stat = si["bootstrap_sd"]
frames = dict(zip(names, np.abs(p1[2:5] - p0[2:5])))
err = np.array([np.array(r["est"]) - np.array(r["truth"]) for r in tw])
err[:, 2] = np.where(np.array([r["truth"][1] for r in tw]) > 0, err[:, 2], 0)   # angle undefined when ellip = 0
method = dict(zip(names, np.abs(err).max(0)))
total = {n: float(np.sqrt(stat[n] ** 2 + frames[n] ** 2 + method[n] ** 2)) for n in names}
mn_scale = [mn[f]["low_g"]["scale_best"] for f in ("frame0", "frame1")]

prof = {
    "format": "tem-view-profile/1", "preset": "cryo300", "calibrated": {
        "rings": {"camLCal": val["camLCal"], "ellip": val["ellip"], "ellipAng": val["ellipAng"],
                  "source": "real Si [011] SAED, FEI Titan 300 kV, nominal L 478 mm, Ceta bin 8 (Track B)"}},
    "name": "Track B: FEI Titan 300 kV, diffraction-calibrated (Si [011])",
    "gun": "Schottky FEG", "dE": 0.8, "Cc": 2.7, "CsUnc": 2.7, "corrector": False, "dVV": 5e-07, "dII": 5e-07,
    "brightness": 100000000, "convTEM": 0.03, "magCal": 1, "sourceSize": 1.2, "scanAspect": 1, "scanShear": 0,
    "edsFWHM": 136, "holoMu0": 0.8, "holoCoh": 25,
    "camLCal": float(val["camLCal"]), "ellip": float(val["ellip"]), "ellipAng": float(val["ellipAng"]),
}
unc = {
    "fitted": {n: dict(value=float(val[n]), sd_total=total[n], sd_bootstrap=float(stat[n]), frame_difference=float(frames[n]),
                       method_max_roundtrip_error=float(method[n])) for n in names},
    "camLCal_meaning": "true / nominal camera length relative to the Velox calibration at 480 mm (0.0090095 1/A per binned px)",
    "transfer_to_other_specimens": dict(
        mnte_best_camLCal=mn_scale, difference_vs_si=[float(s / val["camLCal"] - 1) for s in mn_scale],
        note="MnTe 5 min later gives camLCal ~1.004, 1.5 % below Si: either a different specimen height or a non-bulk MnTe lattice; "
             "treat camLCal as +-1.5 % when moving to another specimen without refocusing on a standard"),
    "not_constrained": [k for k in ("CsUnc", "Cc", "dE", "convTEM", "magCal", "sourceSize", "scanAspect", "scanShear")],
    "not_constrained_note": "preset cryo300 values; a diffraction pattern carries no information on them",
}
json.dump(prof, open("c1_trackB/trackB.profile.json", "w"), indent=1)
json.dump(unc, open("c1_trackB/trackB_uncertainty.json", "w"), indent=1)
for n in names:
    u = unc["fitted"][n]
    print(f"{n:9s} {u['value']:.5f} +- {u['sd_total']:.5f}  (bootstrap {u['sd_bootstrap']:.5f}, frames {u['frame_difference']:.5f}, method {u['method_max_roundtrip_error']:.5f})")
print("MnTe camLCal", mn_scale)
