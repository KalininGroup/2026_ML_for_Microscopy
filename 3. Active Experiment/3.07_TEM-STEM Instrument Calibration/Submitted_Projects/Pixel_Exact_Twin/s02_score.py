# Score the fitted profiles of the synthetic instruments with the challenge's own scorer,
# compare with the default instrument, and check whether the reported 1-sigma errors are honest.
import json
import os
import sys
import numpy as np

# --- settings ---
KIT = "/home/claude/next/TEM-view-hackathon-2026"
SCORER_DIR = KIT + "/challenges/01-twin-vs-reality"
SYN = "synthetic"
RES = "results"
OUT = "results/summary.json"
DEFAULT_PROFILE = "default_profile.json"
FIELDS = ["CsUnc", "Cc", "dE", "convTEM", "magCal", "camLCal", "ellip", "ellipAng",
          "sourceSize", "scanAspect", "scanShear"]

sys.path.insert(0, SCORER_DIR)
import score_profile  # noqa: E402  (the organizers' scorer, unchanged)

default = json.load(open(DEFAULT_PROFILE))
rows = []
for inst in sorted(os.listdir(SYN)):
    rep_path = os.path.join(RES, inst, "fit_report.json")
    if not os.path.exists(rep_path):
        continue
    ans = json.load(open(os.path.join(SYN, inst, "ANSWER.json")))["profile"]
    mine = json.load(open(os.path.join(RES, inst, inst + ".profile.json")))
    rep = json.load(open(rep_path))
    s_mine = score_profile.score(mine, ans)
    s_def = score_profile.score(default, ans)
    z = {}
    errs_inst = {}
    for k in FIELDS:
        sd = rep["uncertainty_1sd"][k]
        err = mine[k] - ans[k]
        if k == "ellipAng":
            err = (err + 90) % 180 - 90
        z[k] = float(err / max(sd, 1e-12))
        errs_inst[k] = float(err)
    rows.append({"instrument": inst, "ours": s_mine, "default": s_def["total"],
                 "z": z, "err": errs_inst, "seconds": rep["seconds"],
                 "deviance_per_px": {s: rep["stages"][s]["deviance_per_px"]
                                     for s in rep["stages"]}})
    print(inst, "ours", s_mine["total"], "default", s_def["total"],
          "time %.0f s" % rep["seconds"])

# --- summary over instruments ---
tot = np.array([r["ours"]["total"] for r in rows])
dft = np.array([r["default"] for r in rows])
per = {k: float(np.mean([r["ours"]["per_parameter"][k] for r in rows])) for k in FIELDS}
within2 = {}
for k in FIELDS:
    zs = np.array([abs(r["z"][k]) for r in rows])
    within2[k] = float(np.mean(zs <= 2))
# empirical error: the honest uncertainty to quote for a new instrument
rms = {}
for k in FIELDS:
    errs = []
    for r in rows:
        errs.append(r["err"][k])
    rms[k] = float(np.sqrt(np.mean(np.square(errs))))
summary = {"n": len(rows), "rms_error": rms, "ours_mean": float(tot.mean()), "ours_min": float(tot.min()),
           "ours_max": float(tot.max()), "default_mean": float(dft.mean()),
           "per_parameter_mean": per, "fraction_within_2sd": within2, "rows": rows}
json.dump(summary, open(OUT, "w"), indent=1)
print("mean score: ours %.1f (min %.1f, max %.1f), default %.1f over %d instruments"
      % (tot.mean(), tot.min(), tot.max(), dft.mean(), len(rows)))
print("per parameter:", {k: round(v, 1) for k, v in per.items()})
print("rms error:", {k: float("%.3g" % v) for k, v in rms.items()})
print("within 2 sd:", {k: round(v, 2) for k, v in within2.items()})
